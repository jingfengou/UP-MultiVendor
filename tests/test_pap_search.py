import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from up.models.model_helper import ModelHelper
from up.runner.base_runner import BaseRunner
from up.tasks.det.plugins.pap.search.codec import (
    THETA_DIMS,
    decode_theta,
    encode_parameters,
)
from up.tasks.det.plugins.pap.search.engine import (
    AUTHOR_POLICY,
    _candidate_result_matches,
    _device_environment,
    _load_checkpoint,
    _save_checkpoint,
    _validate_search_signature,
    apply_run_overrides,
    apply_search_recipe,
    enable_pap,
    load_config,
    materialize_policy_config,
    parse_ap,
    search_data_paths,
    write_json,
)
from up.tasks.det.plugins.pap.search.policy import TruncatedNormalPolicy
from up.utils.general.registry_factory import SUBCOMMAND_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPAPSearch(unittest.TestCase):
    def test_single_batch_run_evaluates_and_saves(self):
        runner = BaseRunner.__new__(BaseRunner)
        runner.config = {"trainer": {}, "runtime": {"async_norm": False}}
        runner.start_iter, runner.max_iter = 0, 1
        runner.execution = False
        runner.is_eval = True
        runner.only_save_latest = False
        runner.ema = None
        runner.model = Mock()
        runner.device = "cpu"
        runner.lr_scheduler = Mock(accumulate=1)
        runner._hooks = Mock()
        runner.get_batch = Mock()
        runner.forward_train = Mock()
        runner.backward = Mock()
        runner.update = Mock()
        runner.evaluate = Mock()
        runner.save = Mock()
        runner.train()
        runner.evaluate.assert_called_once()
        runner.save.assert_called_once()
        runner.lr_scheduler.step.assert_called_once()
        runner._hooks.assert_called_with("after_train")

    def test_up_command_can_apply_author_policy_without_search_arguments(self):
        parser = argparse.ArgumentParser()
        SUBCOMMAND_REGISTRY.get("pap")().add_subparser("pap", parser.add_subparsers())
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "pap.yaml"
            args = parser.parse_args(
                [
                    "pap",
                    "apply",
                    "--policy",
                    "author",
                    "--output-config",
                    str(output),
                    "--config",
                    str(REPO_ROOT / "configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml"),
                ]
            )
            args.run(args)
            data = load_config(output)
            self.assertEqual(data["trainer"]["max_epoch"], 100)
            self.assertEqual(
                data["net"][-1]["kwargs"]["cfg"]["pap_loss"]["type"], "parameterized_ap"
            )

    def test_82_dim_round_trip(self):
        theta = [((index % 9) + 1) / 10 for index in range(THETA_DIMS)]
        decoded = decode_theta(theta)
        recovered = encode_parameters(decoded)
        torch.testing.assert_close(
            torch.tensor(recovered), torch.tensor(theta), atol=1e-6, rtol=1e-6
        )
        for curve in decoded["rpn_ctrl_points"] + decoded["roi_ctrl_points"]:
            self.assertEqual(curve[:2], [0.0, 0.0])
            self.assertEqual(curve[-2:], [1.0, 1.0])
            self.assertTrue(all(a <= b for a, b in zip(curve[0::2], curve[2::2])))
            self.assertTrue(all(a <= b for a, b in zip(curve[1::2], curve[3::2])))

    def test_policy_update_and_checkpoint_resume(self):
        torch.manual_seed(7)
        policy = TruncatedNormalPolicy()
        samples = policy.sample(4)
        self.assertEqual(tuple(samples.shape), (4, THETA_DIMS))
        self.assertTrue(((samples >= 0) & (samples <= 1)).all())
        old_mean = policy.mean.detach().clone()
        policy.update(
            samples,
            [0.1, 0.3, 0.5, 0.9],
            policy.sigma,
            lr=0.01,
            clip_eps=0.1,
            steps=4,
        )
        self.assertFalse(torch.equal(policy.mean.detach(), old_mean))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "state.pt"
            signature = {"rounds": 40, "samples": 8}
            _save_checkpoint(
                checkpoint, policy, 2, [{"round": 0}], None, None, signature
            )
            restored = TruncatedNormalPolicy()
            state = _load_checkpoint(checkpoint, restored)
            self.assertEqual(state["next_round"], 2)
            torch.testing.assert_close(restored.mean, policy.mean)
            torch.testing.assert_close(restored.sigma, policy.sigma)
            _validate_search_signature(state, signature)
            with self.assertRaises(ValueError):
                _validate_search_signature(state, {"rounds": 40, "samples": 4})

    def test_pap_config_keeps_heads_independent(self):
        config = load_config(
            REPO_ROOT / "configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml"
        )
        theta = [0.5] * THETA_DIMS
        updated = enable_pap(config, theta)
        modules = {module["name"]: module for module in updated["net"]}
        self.assertEqual(
            modules["rpn_post_process"]["type"],
            "up.tasks.det.plugins.pap.postprocess.PAPRPNPost",
        )
        self.assertEqual(
            modules["bbox_head_post_process"]["type"],
            "up.tasks.det.plugins.pap.postprocess.PAPBboxPost",
        )
        self.assertEqual(
            modules["rpn_post_process"]["kwargs"]["cfg"]["roi_supervisor"]["type"],
            "rpn",
        )
        self.assertEqual(modules["bbox_head"]["kwargs"]["num_classes"], 81)
        self.assertEqual(
            modules["bbox_head"]["kwargs"]["cfg"]["class_activation"], "sigmoid"
        )
        self.assertEqual(
            modules["bbox_head_pre_process"]["kwargs"]["cfg"]["bbox_supervisor"][
                "kwargs"
            ]["sampler"],
            {"type": "keep_all"},
        )
        rpn_cfg = modules["rpn_post_process"]["kwargs"]["cfg"]
        self.assertTrue(rpn_cfg["roi_supervisor"]["kwargs"]["return_pos_inds"])
        self.assertEqual(rpn_cfg["bbox_normalize"]["stds"], [0.1, 0.1, 0.2, 0.2])
        self.assertEqual(config["net"][-1]["type"], "bbox_post")
        for name in ("roi_head", "bbox_head"):
            self.assertNotIn("reg_weight", modules[name]["kwargs"])
        for name in ("rpn_post_process", "bbox_head_post_process"):
            self.assertEqual(modules[name]["kwargs"]["cfg"]["reg_weight"], 1.0)

    def test_author_recipes_and_search_split(self):
        config = load_config(
            REPO_ROOT / "configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml"
        )
        modules = {module["name"]: module for module in config["net"]}
        self.assertEqual(config["trainer"]["optimizer"]["kwargs"]["lr"], 0.00125)
        self.assertEqual(config["trainer"]["max_epoch"], 12)
        self.assertFalse(config["runtime"]["aligned"])
        self.assertEqual(
            config["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"], 2
        )
        self.assertEqual(
            modules["rpn_post_process"]["kwargs"]["cfg"]["roi_supervisor"]["type"],
            "rpn",
        )
        bbox_sampler = modules["bbox_head_pre_process"]["kwargs"]["cfg"][
            "bbox_supervisor"
        ]["kwargs"]["sampler"]
        self.assertEqual(
            bbox_sampler,
            {
                "type": "naive",
                "kwargs": {"batch_size": 512, "positive_percent": 0.25},
            },
        )
        self.assertAlmostEqual(
            enable_pap(config, [0.5] * THETA_DIMS, global_batch_size=32)["trainer"][
                "optimizer"
            ]["kwargs"]["lr"],
            0.012,
        )

        paths = search_data_paths(config)
        self.assertTrue(paths["train_annotations"].endswith("search_train2017.json"))
        self.assertTrue(paths["val_annotations"].endswith("search_val2017.json"))
        self.assertEqual(paths["train_image_root"], paths["val_image_root"])

        candidate = apply_search_recipe(config, [0.5] * THETA_DIMS, gpus=4)
        candidate_modules = {module["name"]: module for module in candidate["net"]}
        self.assertEqual(candidate["trainer"]["max_epoch"], 1)
        self.assertEqual(candidate["trainer"]["test_freq"], 1)
        self.assertEqual(
            candidate["trainer"]["lr_scheduler"]["kwargs"]["milestones"], []
        )
        self.assertEqual(
            candidate_modules["bbox_head_post_process"]["kwargs"]["cfg"][
                "bbox_predictor"
            ]["kwargs"]["bbox_score_thresh"],
            0.5,
        )
        formal = apply_run_overrides(enable_pap(config, [0.5] * THETA_DIMS), epochs=100)
        self.assertEqual(formal["trainer"]["test_freq"], 1)
        self.assertEqual(formal["trainer"]["save_freq"], 1)
        reusable = materialize_policy_config(
            config,
            [0.5] * THETA_DIMS,
            global_batch_size=64,
            pretrained=str(REPO_ROOT / "weights/resnet50.pth"),
            run_dir="outputs/pap_final",
        )
        self.assertEqual(reusable["trainer"]["max_epoch"], 100)
        self.assertTrue(reusable["runtime"]["aligned"])
        self.assertEqual(
            reusable["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"], 8
        )
        self.assertEqual(
            reusable["dataset"]["train"]["dataset"]["kwargs"]["transformer"][0]["type"],
            "photometric_distortion",
        )
        self.assertEqual(
            reusable["dataset"]["train"]["dataset"]["kwargs"]["meta_file"],
            "coco/annotations/instances_train2017.json",
        )
        self.assertEqual(
            reusable["saver"]["pretrain_model"],
            str((REPO_ROOT / "weights/resnet50.pth").resolve()),
        )
        self.assertFalse(reusable["saver"]["auto_resume"])

    def test_registered_model_build_and_empty_roi_inference(self):
        config = load_config(
            REPO_ROOT / "configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml"
        )
        model = ModelHelper(enable_pap(config, [0.5] * THETA_DIMS)["net"])
        model.eval()
        self.assertEqual(model.bbox_head.fc_rcnn_cls.out_features, 80)
        output = model.bbox_head_post_process(
            {
                "bbox_preds": (
                    torch.empty((0, 80)),
                    torch.empty((0, 320)),
                ),
                "recover_inds": torch.empty((0,), dtype=torch.long),
                "rois": torch.empty((0, 5)),
                "image_info": [[32, 32, 1.0]],
            }
        )
        self.assertEqual(tuple(output["dt_bboxes"].shape), (1, 7))
        self.assertTrue(torch.isfinite(output["dt_bboxes"]).all())

    def test_author_parameters_and_device_group_reuse(self):
        author = json.loads(AUTHOR_POLICY.read_text(encoding="utf-8"))
        theta = encode_parameters(author)
        decoded = decode_theta(theta)
        for key in ("rpn_ctrl_points", "roi_ctrl_points"):
            torch.testing.assert_close(
                torch.tensor(decoded[key]), torch.tensor(author[key]), atol=1e-6, rtol=0
            )
        for key, value in author["reg_weights"].items():
            self.assertAlmostEqual(decoded["reg_weights"][key], value, places=6)

        environment, count = _device_environment("CUDA_VISIBLE_DEVICES=0,1;2,3", 1)
        self.assertEqual(environment, {"CUDA_VISIBLE_DEVICES": "2,3"})
        self.assertEqual(count, 2)

    def test_cached_reward_requires_matching_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reward.json"
            signature = {"epochs": 1, "world_size": 2}
            write_json(path, {"ap": 0.4, "evaluation_signature": signature})
            self.assertEqual(_candidate_result_matches(path, signature)["ap"], 0.4)
            with self.assertRaises(ValueError):
                _candidate_result_matches(path, {"epochs": 2, "world_size": 2})

    def test_parse_up_coco_metric(self):
        log = """
copypaste: Task bbox
copypaste: AP,AP50,AP75
copypaste: 0.4123,0.6011,0.4522
"""
        self.assertAlmostEqual(parse_ap(log), 0.4123)


if __name__ == "__main__":
    unittest.main()
