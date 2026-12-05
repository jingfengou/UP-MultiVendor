import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from tools import prepare_training_init
from up.models import model_helper
from up.platform.cambricon_mlu.runtime import Backend as MluBackend
from up.runtime import backend
from up.tasks.det.plugins.detr.data.data_builder import DetrDataset, DetrLoader
from up.tasks.det.plugins.detr.utils import source_helper as detr_source
from up.tasks.det.plugins.yolo11.runner import Yolo11Runner
from up.tasks.det.plugins.yolo26.data.data_builder import YOLO26Loader
from up.tasks.det.plugins.yolo26.models.model import _mlu_select_topk_candidates
from up.tasks.det.plugins.yolo26.utils import inference_helper
from up.tasks.det.plugins.yolo26.utils import source_helper as yolo_source
from up.utils.env import gene_env
from up.utils.general import yaml_loader


class AdapterConfigurationTest(unittest.TestCase):
    def test_yolo11_reads_one_checkpoint_for_weights_and_resume_state(self):
        runner = object.__new__(Yolo11Runner)
        runner.saver, runner.ema, runner.model = Mock(), Mock(), Mock()
        runner.training, runner.execution = False, {}
        saved = {
            "model": {"weight": torch.ones(1)},
            "ema": {"updates": 8},
            "yolo11": {"successful_updates": 7, "amp_skips": 1, "best_metric": 0.4},
            "rank_states": [{"rank": 0}],
        }
        runner.saver.load_pretrain_or_resume.return_value = saved
        runner.resume_model()
        runner.saver.load_pretrain_or_resume.assert_called_once_with()
        runner.model.load.assert_called_once_with(saved["model"])
        runner.ema.load_state_dict.assert_called_once_with(saved["ema"])
        self.assertEqual(runner.successful_updates, 7)
        self.assertEqual(runner.amp_skips, 1)
        self.assertEqual(runner.best_metric, 0.4)
        self.assertEqual(runner._resume_states, saved["rank_states"])

    def test_initial_weight_receipt_describes_the_saved_constructor_state(self):
        network = torch.nn.Linear(1, 1)
        network.load_state_dict({"weight": torch.ones(1, 1), "bias": torch.zeros(1)})
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp, "init.pth")
            with (
                patch.object(
                    sys,
                    "argv",
                    ["init", "--config", "cfg", "--output", str(checkpoint)],
                ),
                patch.object(yaml_loader, "load_yaml", return_value={"net": []}),
                patch.object(gene_env, "set_random_seed"),
                patch.object(model_helper, "ModelHelper", return_value=network),
            ):
                prepare_training_init.main()
            receipt = json.loads(checkpoint.with_suffix(".pth.json").read_text())
            self.assertEqual(receipt["initialization"], "model_constructor")
            self.assertNotIn("pretrained", receipt)
            self.assertEqual(
                receipt["sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            )
            saved = torch.load(checkpoint, weights_only=True)["model"]
            torch.testing.assert_close(saved, network.state_dict())

    def test_mlu_fair_and_detr_dnn_options(self):
        cnnl = SimpleNamespace(allow_tf32=True, deterministic=True)
        matmul = SimpleNamespace(allow_tf32=True)
        with (
            patch.object(torch.backends, "cnnl", cnnl, create=True),
            patch.object(
                torch.backends, "mlu", SimpleNamespace(matmul=matmul), create=True
            ),
        ):
            adapter = object.__new__(MluBackend)
            with self.assertWarnsRegex(RuntimeWarning, "benchmark"):
                adapter.configure_dnn({"benchmark": True, "allow_tf32": False})
            self.assertFalse(cnnl.allow_tf32 or matmul.allow_tf32)
            adapter.configure_dnn(
                {"benchmark": False, "deterministic": False, "allow_tf32": False}
            )
            self.assertFalse(cnnl.deterministic)

    def test_detr_distributed_coco_keeps_first_record_per_image(self):
        coco = SimpleNamespace(params=SimpleNamespace(imgIds=[]))
        dataset = DetrDataset(None)
        dataset.gather_on_cpu = True
        local = np.array([[[30, 10]]])
        dataset.evaluator = SimpleNamespace(
            img_ids=[3, 1], eval_imgs={"bbox": [local]}, coco_eval={"bbox": coco}
        )
        records = [([3, 1], local), ([2, 3], np.array([[[20, 33]]]))]
        with patch(
            "up.tasks.det.plugins.detr.data.data_builder.all_gather",
            return_value=records,
        ):
            dataset.finish_evaluation()
        self.assertEqual(coco.params.imgIds, [1, 2, 3])
        self.assertEqual(coco.evalImgs, [10, 20, 30])
        self.assertIsNot(coco._paramsEval, coco.params)

    @unittest.skipUnless(
        os.environ.get("YOLO26_DETECT_SOURCE"), "needs pinned detection checkout"
    )
    def test_mlu_topk_matches_pinned_yolo26_assigner(self):
        yolo_source.load_source(
            os.environ["YOLO26_DETECT_SOURCE"],
            "5ff887c83031b20b0c0919b34be67bdba59e75fef445f15d1b1f39f4eaa36ab7",
        )
        from ultralytics.utils.tal import TaskAlignedAssigner

        assigner = TaskAlignedAssigner(topk=3)
        metrics = torch.tensor([[[9.0, 7.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0]]])
        partial = torch.tensor([[[True, False, False], [True, False, True]]])
        for dtype in (torch.float16, torch.float32):
            values = metrics.to(dtype)
            for mask in (None, partial, ~partial):
                torch.testing.assert_close(
                    _mlu_select_topk_candidates(assigner, values, mask),
                    assigner.select_topk_candidates(values, mask),
                    rtol=0,
                    atol=0,
                )

    def test_default_runtime_uses_registered_factory(self):
        class DefaultAdapter(backend.RuntimeBackend):
            pass

        with (
            patch.object(backend, "_runtime", None),
            patch.dict(backend._PLATFORMS),
            patch.dict(backend._backend_classes),
        ):
            backend.register_backend(
                "nvidia",
                device_type="cuda",
                dist_backend="nccl",
                backend_class=DefaultAdapter,
                replace=True,
            )
            self.assertIsInstance(backend.get_runtime(), DefaultAdapter)
            self.assertIs(backend.get_runtime(), backend.setup_runtime({}))

    def test_pinned_source_has_priority_without_duplicate_search_paths(self):
        for module, digest, packages in [
            (detr_source, detr_source.package_digest, ["models", "datasets", "util"]),
            (yolo_source, yolo_source.source_digest, ["ultralytics"]),
        ]:
            with (
                self.subTest(packages=packages),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(sys.modules),
                patch.object(sys, "path", sys.path.copy()),
            ):
                source = Path(tmp, "pinned").resolve()
                other = Path(tmp, "other").resolve()
                for name in packages:
                    sys.modules.pop(name, None)
                    for root in (source, other):
                        (root / name).mkdir(parents=True)
                        (root / name / "__init__.py").touch()
                for filename in ("main.py", "engine.py"):
                    (source / filename).touch()
                sys.path[:0] = [str(other), str(source)]
                pin = digest(source)
                loaded = module.load_source(source, pin)
                self.assertEqual(Path(loaded.__file__).parent.parent, source)
                self.assertIs(module.load_source(source, pin), loaded)
                self.assertEqual(sys.path.count(str(source)), 1)

    def test_detection_confidence_follows_recipe_including_zero(self):
        predictor = object.__new__(inference_helper.YOLO26Inference)
        predictor.detector = Mock()
        predictor.recipe = {"iou": 0.7, "max_det": 300}
        utils = Mock()
        nms = utils.nms.non_max_suppression
        nms.return_value = []
        output = {"official_predictions": [], "origin_image": [], "filenames": []}
        with (
            patch.dict(sys.modules, {"ultralytics.utils": utils}),
            patch.object(inference_helper, "official_model"),
        ):
            for configured, expected in [(None, 0.25), (0, 0), (0.8, 0.8)]:
                predictor.recipe["conf"] = configured
                predictor.map_back(output)
                self.assertEqual(nms.call_args.kwargs["conf_thres"], expected)

    def test_loaders_resume_only_between_epochs(self):
        class Batches(list):
            dataset = SimpleNamespace()
            batch_sampler = None
            batch_size = 1

        batches = Batches([("im1", "gt1"), ("im2", "gt2")])
        for loader, expected in [
            (YOLO26Loader(batches, batches.dataset), list(batches)),
            (DetrLoader(batches), [{"samples": x, "targets": y} for x, y in batches]),
        ]:
            with self.subTest(loader=type(loader).__name__):
                for iteration in (0, 2, 4):
                    loader.set_start_iter(iteration)
                    self.assertEqual(list(loader), expected)
                with self.assertRaises(ValueError):
                    loader.set_start_iter(1)
