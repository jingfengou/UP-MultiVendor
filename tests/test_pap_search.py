import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from up.commands import train
from up.models.model_helper import ModelHelper
from up.runner.base_runner import BaseRunner
from up.search.builder import build_search
from up.search.devices import candidate_devices
from up.search.ppo import TruncatedNormalPolicy
from up.tasks.det.plugins.pap.codec import (
    THETA_DIMS,
    decode_theta,
    default_policy_parameters,
    encode_parameters,
)
from up.tasks.det.plugins.pap.search import (
    AUTHOR_POLICY,
    PAPSearch,
    _candidate_result_matches,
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
from up.utils.general.registry_factory import SUBCOMMAND_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
PAP_CONFIG = REPO_ROOT / "configs/det/faster_rcnn/pap_ppo.yaml"


def train_args(*options):
    parser = argparse.ArgumentParser()
    train.Train().add_subparser("train", parser.add_subparsers())
    return parser.parse_args(["train", "--config", str(PAP_CONFIG), *options])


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
        with tempfile.TemporaryDirectory() as folder:
            self.assertNotIn("pap", SUBCOMMAND_REGISTRY)
            output = Path(folder) / "final_policy.yaml"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "up",
                    "train",
                    "--config",
                    str(PAP_CONFIG),
                    "--ng",
                    "8",
                    "--opts",
                    "search.kwargs.policy",
                    "author",
                    "search.kwargs.work_dir",
                    folder,
                    "search.kwargs.retrain",
                    "False",
                    "runtime.platform",
                    "metax_cuda",
                ],
                cwd=REPO_ROOT,
                env={
                    **os.environ,
                    "RESNET50_PRETRAINED": "unused.pth",
                    "WORLD_SIZE": "1",
                },
                check=True,
            )
            data = load_config(output)
            self.assertNotIn("search", data)
            self.assertEqual(data["runtime"]["platform"], "metax_cuda")
            self.assertEqual(data["runtime"]["expected_world_size"], 8)
            self.assertAlmostEqual(data["trainer"]["optimizer"]["kwargs"]["lr"], 0.024)
            self.assertEqual(data["trainer"]["max_epoch"], 100)
            self.assertEqual(
                data["net"][-1]["kwargs"]["cfg"]["pap_loss"]["type"], "parameterized_ap"
            )

    def test_author_policy_four_devices_keeps_global_batch_and_lr(self):
        base = load_config(PAP_CONFIG.with_name("faster_rcnn_r50_fpn.yaml"))
        with tempfile.TemporaryDirectory() as folder:
            runner = PAPSearch(
                work_dir=folder, policy="author", final_batch_size_per_gpu=16
            )
            config = load_config(runner.run(base, num_gpus=4, port=29700))
            self.assertEqual(config["runtime"]["expected_world_size"], 4)
            self.assertEqual(
                config["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"], 16
            )
            self.assertAlmostEqual(
                config["trainer"]["optimizer"]["kwargs"]["lr"], 0.024
            )
            self.assertEqual(
                base["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"], 2
            )
            runner.final_batch_size_per_gpu = 0
            with self.assertRaisesRegex(ValueError, "final_batch_size_per_gpu"):
                runner.run(base, num_gpus=4, port=29700)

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
        policy = TruncatedNormalPolicy(default_policy_parameters())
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
            restored = TruncatedNormalPolicy(default_policy_parameters())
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

    def test_author_parameters(self):
        author = json.loads(AUTHOR_POLICY.read_text(encoding="utf-8"))
        theta = encode_parameters(author)
        decoded = decode_theta(theta)
        for key in ("rpn_ctrl_points", "roi_ctrl_points"):
            torch.testing.assert_close(
                torch.tensor(decoded[key]), torch.tensor(author[key]), atol=1e-6, rtol=0
            )
        for key, value in author["reg_weights"].items():
            self.assertAlmostEqual(decoded["reg_weights"][key], value, places=6)

    def test_device_groups_respect_budget_and_parent_mask(self):
        for platform, key in (
            ("nvidia", "CUDA_VISIBLE_DEVICES"),
            ("metax_cuda", "CUDA_VISIBLE_DEVICES"),
            ("cambricon_mlu", "MLU_VISIBLE_DEVICES"),
            ("ascend_npu", "ASCEND_RT_VISIBLE_DEVICES"),
        ):
            with (
                self.subTest(platform=platform),
                patch.dict(os.environ, {key: "4,5,6,7"}),
            ):
                self.assertEqual(
                    candidate_devices(platform, 2, 8, 1),
                    [({key: "4"}, 1), ({key: "5"}, 1)],
                )
                self.assertEqual(
                    candidate_devices(platform, 4, 2, 2),
                    [({key: "4,5"}, 2), ({key: "6,7"}, 2)],
                )
                self.assertEqual(
                    candidate_devices(platform, 4, 2, 1, key + "=5;7")[1],
                    ({key: "7"}, 1),
                )
                for invalid in ("4;4", "4;0", "4;", "4;7,7"):
                    with self.assertRaises(ValueError):
                        candidate_devices(platform, 4, 2, 1, key + "=" + invalid)
                with self.assertRaises(ValueError):
                    candidate_devices(platform, 8, 8, 1)

    def test_policy_supports_other_dimensions(self):
        policy = TruncatedNormalPolicy([0.4, 0.6])
        samples = policy.sample(3)
        self.assertEqual(tuple(samples.shape), (3, 2))
        policy.update(samples, [1, 0, 2], policy.sigma, steps=3)
        with self.assertRaises(ValueError):
            TruncatedNormalPolicy([0.2]).load_state_dict(policy.state_dict())

    def test_search_uses_worker_groups_and_launches_one_final_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "pretrained.pth"
            weights.touch()
            for name in ("search_train2017.json", "search_val2017.json"):
                (root / name).write_text("{}")
            calls = {}

            def candidate(command, *, env, stdout, **kwargs):
                path = Path(command[command.index("--config") + 1])
                index = int(path.parent.name.split("-")[-1])
                calls[index] = (command, env["CUDA_VISIBLE_DEVICES"], load_config(path))
                stdout.write(json.dumps({"bbox.AP": (index + 1) / 10}))
                return subprocess.CompletedProcess(command, 0)

            opts = [
                "search.kwargs.work_dir",
                str(root),
                "search.kwargs.rounds",
                "1",
                "search.kwargs.samples",
                "4",
                "search.kwargs.update_steps",
                "4",
                "runtime.platform",
                "metax_cuda",
                "base.dataset.train.dataset.kwargs.meta_file",
                str(root / "full_train.json"),
                "dataset.train.dataset.kwargs.image_reader.kwargs.image_dir",
                str(root),
            ]
            environ = {
                "WORLD_SIZE": "1",
                "RESNET50_PRETRAINED": str(weights),
                "CUDA_VISIBLE_DEVICES": "4,6",
            }
            with (
                patch.dict(os.environ, environ),
                patch("subprocess.run", side_effect=candidate) as spawn,
                patch.object(train, "setup_runtime") as setup,
                patch.object(train, "launch") as launch,
            ):
                args = train_args("--ng", "2", "--opts", *opts)
                args.run(args)
                self.assertEqual(spawn.call_count, 4)
                setup.assert_called_once()
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[1:3], (2, 1))
                self.assertEqual([calls[i][1] for i in range(4)], ["4", "6", "4", "6"])
                for command, _, cfg in calls.values():
                    self.assertEqual(command[1:4], ["-m", "up", "train"])
                    self.assertEqual(command[command.index("--ng") + 1], "1")
                    self.assertNotIn("search", cfg)
                    self.assertEqual(cfg["runtime"]["platform"], "metax_cuda")
                    self.assertEqual(cfg["runtime"]["expected_world_size"], 1)
                    self.assertEqual(cfg["runtime"]["runner"]["type"], "base")
                    self.assertEqual(cfg["trainer"]["max_epoch"], 1)
                    self.assertAlmostEqual(
                        cfg["trainer"]["optimizer"]["kwargs"]["lr"], 0.003
                    )
                    self.assertEqual(
                        Path(
                            cfg["dataset"]["test"]["dataset"]["kwargs"]["meta_file"]
                        ).name,
                        "search_val2017.json",
                    )
                final = args.training_config
                self.assertEqual(Path(args.config), root / "final_policy.yaml")
                self.assertNotIn("search", final)
                self.assertEqual(final["runtime"]["expected_world_size"], 2)
                self.assertEqual(final["trainer"]["max_epoch"], 100)
                self.assertAlmostEqual(
                    final["trainer"]["optimizer"]["kwargs"]["lr"], 0.006
                )
                self.assertEqual(
                    final["dataset"]["train"]["dataset"]["kwargs"]["meta_file"],
                    str(root / "full_train.json"),
                )
                self.assertEqual(
                    json.loads((root / "best_reward_sample.json").read_text())["ap"],
                    0.4,
                )
                self.assertEqual(
                    json.loads((root / "final_policy.json").read_text())[
                        "completed_rounds"
                    ],
                    1,
                )
                resume = [
                    "search.kwargs.resume",
                    str(root / "search_state.pt"),
                    "search.kwargs.retrain",
                    "False",
                ]
                train._main(train_args("--ng", "2", "--opts", *opts, *resume))
                self.assertEqual(spawn.call_count, 4)
                setup.assert_called_once()
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    train._main(
                        train_args(
                            "--ng",
                            "2",
                            "--opts",
                            *opts,
                            *resume,
                            "runtime.random_seed",
                            "73",
                        )
                    )

    def test_search_validation_before_launch(self):
        config = {"type": "pap_ppo", "kwargs": {"work_dir": "unused", "samples": 1}}
        self.assertIsInstance(build_search(config), PAPSearch)
        with (
            patch.dict(os.environ, RESNET50_PRETRAINED="unused.pth", WORLD_SIZE="1"),
            patch.object(train, "setup_runtime") as setup,
        ):
            for options in (
                ["--evaluate"],
                ["--nm", "2"],
                ["--opts", "search.kwargs.samples", "1"],
            ):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    train._main(train_args(*options))
            with patch.dict(os.environ, WORLD_SIZE="2"), self.assertRaises(ValueError):
                train._main(train_args())
            setup.assert_not_called()

    def test_cached_reward_requires_matching_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reward.json"
            signature = {"epochs": 1, "world_size": 2}
            write_json(path, {"ap": 0.4, "evaluation_signature": signature})
            self.assertEqual(_candidate_result_matches(path, signature)["ap"], 0.4)
            with self.assertRaises(ValueError):
                _candidate_result_matches(path, {"epochs": 2, "world_size": 2})

    def test_pending_round_resumes_without_retraining_finished_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(PAP_CONFIG.with_name("faster_rcnn_r50_fpn.yaml"))
            for name in ("weights.pth", "search_train2017.json", "search_val2017.json"):
                (root / name).touch()
            config["saver"]["pretrain_model"] = str(root / "weights.pth")
            dataset = config["dataset"]["train"]["dataset"]["kwargs"]
            dataset["meta_file"] = str(root / "full.json")
            dataset["image_reader"]["kwargs"]["image_dir"] = str(root)
            search = PAPSearch(
                folder, rounds=1, samples=2, update_steps=4, retrain=False
            )
            candidates = []

            def simulate(command, *, stdout, **kwargs):
                path = Path(command[command.index("--config") + 1])
                candidates.append(path.parent.name)
                if len(candidates) == 2:
                    return subprocess.CompletedProcess(command, 1)
                stdout.write(json.dumps({"bbox.AP": len(candidates) / 10}))
                return subprocess.CompletedProcess(command, 0)

            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                patch("subprocess.run", side_effect=simulate),
            ):
                with self.assertRaisesRegex(RuntimeError, "candidate training failed"):
                    search.run(config, num_gpus=1, port=13333)
                self.assertFalse((root / "final_policy.yaml").exists())
                search.resume = str(root / "search_state.pt")
                self.assertIsNone(search.run(config, num_gpus=1, port=13333))
            self.assertEqual(
                candidates, ["candidate-00", "candidate-01", "candidate-01"]
            )
            final = json.loads((root / "final_policy.json").read_text())
            self.assertFalse(
                torch.allclose(
                    torch.tensor(final["theta"]),
                    torch.tensor(default_policy_parameters()),
                )
            )

    def test_parse_up_coco_metric(self):
        log = """
copypaste: Task bbox
copypaste: AP,AP50,AP75
copypaste: 0.4123,0.6011,0.4522
"""
        self.assertAlmostEqual(parse_ap(log), 0.4123)
        self.assertAlmostEqual(parse_ap(log + log.replace("0.4123", "0.4321")), 0.4321)
        self.assertAlmostEqual(parse_ap(log + '{"bbox.AP": 0.432123}'), 0.432123)


if __name__ == "__main__":
    unittest.main()
