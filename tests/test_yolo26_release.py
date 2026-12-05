import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torchvision
import yaml
from PIL import Image

from tools.predict_image import Predictor, serve
from tools.render_yolo26 import render
from up.runner.base_runner import BaseRunner
from up.tasks.det.plugins.yolo26.data.data_builder import YOLO26Dataset, YOLO26Loader
from up.tasks.det.plugins.yolo26.utils.inference_helper import YOLO26Inference


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "rows", torch.tensor([[[0, 0, 32, 16, 0.8, 1], [0, 0, 32, 16, 0.5, 1]]])
        )

    def forward(self, image):
        return self.rows


class Release(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.image = Path(temp.name) / "wide.png"
        Image.new("RGB", (64, 32)).save(self.image)
        package = self.image.with_suffix(".ts")
        meta = dict(
            format="up-yolo26s-detect-v1", names=["0", "1"], imgsz=32, stride=16
        )
        torch.jit.save(
            torch.jit.script(Head()),
            str(package),
            _extra_files={"up.json": json.dumps(meta)},
        )
        self.predictor = Predictor(package)

    def test_overlapping_boxes_threshold_coordinates_and_render(self):
        output = self.predictor.predict(self.image, confidence=0.4)
        self.assertEqual(
            [row["xyxy"] for row in output["detections"]], [[0, 0, 64, 32]] * 2
        )
        self.assertEqual(render(self.image, output).size, (64, 32))
        self.assertEqual(
            len(self.predictor.predict(self.image, confidence=0.5)["detections"]), 1
        )
        self.assertEqual(
            self.predictor.predict(self.image, confidence=1)["detections"], []
        )

    def test_concurrent_requests_and_errors_are_isolated(self):
        def count(threshold):
            return len(
                self.predictor.predict(self.image, confidence=threshold)["detections"]
            )

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(count, [0.4, 1, 0.5, 0.4])), [2, 0, 1, 2])
        requests = "\n".join(
            [
                "bad json",
                json.dumps({"image": "missing.png", "id": 1}),
                json.dumps({"image": str(self.image), "id": 2}),
            ]
        )
        output = io.StringIO()
        serve(self.predictor, io.StringIO(requests), output)
        bad, missing, good = map(json.loads, output.getvalue().splitlines())
        self.assertIn("error", bad)
        self.assertEqual(missing["id"], 1)
        self.assertIn("error", missing)
        self.assertEqual(good["result"], self.predictor.predict(self.image))

    def test_classification_returns_ranked_probabilities(self):
        class Classifier(torch.nn.Module):
            def forward(self, batch):
                return torch.cat(
                    [batch.mean(dim=(2, 3)), batch.mean(dim=(2, 3)) + 1], dim=1
                ).softmax(dim=1)

        path = self.image.with_suffix(".cls.ts")
        graph = torch.jit.trace(Classifier(), torch.zeros(1, 3, 32, 32))
        meta = dict(format="up-yolo26s-classify-v1", imgsz=32, names=list("abcdef"))
        torch.jit.save(graph, str(path), _extra_files={"up.json": json.dumps(meta)})
        classifier = Predictor(path)
        result = classifier.predict(self.image)
        self.assertNotIn("detections", result)
        top = result["top5"]
        self.assertEqual(len({row["class_id"] for row in top}), 5)
        self.assertEqual(set(row["label"] for row in top[:3]), set("def"))
        self.assertEqual(top, sorted(top, key=lambda row: -row["score"]))
        with self.assertRaisesRegex(ValueError, "detection option"):
            classifier.predict(self.image, confidence=0.1)


def load_detection_backend():
    from up.tasks.det.plugins.yolo26.utils.source_helper import load_source

    root = Path(__file__).resolve().parents[1]
    recipe = root / "configs/benchmarks/reference_aligned/yolo26s_detect.yaml"
    pin = yaml.safe_load(recipe.read_text(encoding="utf-8"))["official"]
    load_source(os.environ["YOLO26_DETECT_SOURCE"], pin["package_sha256"])


class TrainingContracts(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("YOLO26_DETECT_SOURCE"), "needs pinned detection checkout"
    )
    def test_preprocess_preserves_label_order_and_pads_missing_images(self):
        load_detection_backend()
        from ultralytics.utils.loss import v8DetectionLoss
        from ultralytics.utils.ops import xywh2xyxy

        context = SimpleNamespace(device=torch.device("cpu"))
        scale = torch.tensor([320, 640, 320, 640])
        for dtype in (torch.float16, torch.float32):
            targets = torch.tensor(
                [
                    [2, 1, 0.5, 0.5, 0.1, 0.3],
                    [0, 3, 0.1, 0.2, 0.4, 0.4],
                    [2, 0, 0.7, 0.8, 0.2, 0.2],
                ],
                dtype=dtype,
            )
            for rows in (targets, targets[:1], targets[:0]):
                counts = [(rows[:, 0] == i).sum().item() for i in range(4)]
                expected = torch.zeros(4, max(counts), rows.shape[1] - 1)
                for i, count in enumerate(counts):
                    expected[i, :count] = rows[rows[:, 0] == i, 1:]
                expected[..., 1:5] = xywh2xyxy(expected[..., 1:5] * scale)
                actual = v8DetectionLoss.preprocess(context, rows, 4, scale)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @unittest.skipUnless(
        os.environ.get("YOLO26_DETECT_SOURCE"), "needs pinned detection checkout"
    )
    def test_weighted_targets_match_dense_one_hot(self):
        load_detection_backend()
        from ultralytics.utils.tal import TaskAlignedAssigner

        assigner = TaskAlignedAssigner(num_classes=4)
        assigner.bs, assigner.n_max_boxes = 2, 2
        labels = torch.tensor([[[1], [3]], [[0], [1]]])
        boxes = torch.arange(16).reshape(2, 2, 4).float()
        indices = torch.tensor([[0, 0, 1], [1, 0, 1]])
        for foreground in (
            torch.ones_like(indices),
            indices,
            torch.zeros_like(indices),
        ):
            dense = assigner.get_targets(labels, boxes, indices, foreground)
            expected = torch.nn.functional.one_hot(dense[0], num_classes=4)
            expected = expected * foreground.bool().unsqueeze(-1)
            torch.testing.assert_close(dense[2], expected, atol=0, rtol=0)
            for dtype in (torch.float16, torch.float32):
                weights = torch.linspace(0, 1, 6, dtype=dtype).reshape(2, 3, 1)
                actual = assigner.get_targets(
                    labels, boxes, indices, foreground, weights
                )
                for x, y in zip(actual, (*dense[:2], expected * weights)):
                    torch.testing.assert_close(x, y, atol=0, rtol=0)

    @unittest.skipUnless(
        os.environ.get("YOLO26_DETECT_SOURCE"), "needs pinned detection checkout"
    )
    def test_grouped_muon_preserves_parameter_order_and_momentum(self):
        load_detection_backend()
        from ultralytics.optim.muon import MuSGD

        rng = torch.Generator().manual_seed(7)
        shapes = [(4, 8), (9, 3), (2, 1, 2, 2), (4, 8), (9, 3)]
        values = [torch.randn(shape, generator=rng) for shape in shapes]
        for nesterov in (True, False):
            params = [torch.nn.Parameter(x.clone()) for x in values]
            singles = [torch.nn.Parameter(x.clone()) for x in values]
            options = dict(use_muon=True, momentum=0.9, nesterov=nesterov, lr=0.01)
            grouped = MuSGD(params, **options)
            separate = [MuSGD([p], **options) for p in singles]
            for step in range(2):
                for i, (p, single) in enumerate(zip(params, singles)):
                    grad = torch.randn(p.shape, generator=rng)
                    p.grad = None if step == 0 and i == 0 else grad
                    single.grad = None if p.grad is None else grad.clone()
                grouped.step()
                for p, single, optimizer in zip(params, singles, separate):
                    optimizer.step()
                    torch.testing.assert_close(p, single, atol=1e-4, rtol=1e-4)
                    for key, buffer in grouped.state[p].items():
                        torch.testing.assert_close(buffer, optimizer.state[single][key])

    def test_resume_restores_next_optimizer_step(self):
        def components():
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
            return (
                model,
                optimizer,
                torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5),
            )

        def step(model, optimizer, schedule):
            optimizer.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            schedule.step()

        source = components()
        step(*source)
        checkpoint = dict(
            model=source[0].state_dict(),
            optimizer=source[1].state_dict(),
            lr_scheduler=source[2].state_dict(),
            epoch=1,
            execution=dict(
                completed_batches=1, optimizer_updates=1, last_update_batch=0
            ),
        )
        import copy

        resumed = components()
        ctx = SimpleNamespace(
            model=resumed[0],
            optimizer=resumed[1],
            lr_scheduler=resumed[2],
            execution=True,
            training=True,
            fp16=False,
            cur_iter=1,
            ema=None,
            saver=Mock(),
        )
        ctx.saver.load_pretrain_or_resume.return_value = copy.deepcopy(checkpoint)
        BaseRunner.resume_model(ctx)
        self.assertEqual(
            (ctx._completed_batches, ctx.optimizer_updates, ctx._last_update_batch),
            (1, 1, 0),
        )
        step(*source)
        step(*resumed)
        torch.testing.assert_close(source[0].weight, resumed[0].weight, rtol=0, atol=0)
        self.assertEqual(source[2].get_last_lr(), resumed[2].get_last_lr())
        loader = YOLO26Loader(SimpleNamespace(batch_sampler=None, batch_size=1), None)
        loader.loader = [1, 2]
        loader.set_start_iter(2)
        with self.assertRaises(ValueError):
            loader.set_start_iter(1)

    @unittest.skipUnless(
        os.environ.get("YOLO26_DETECT_SOURCE"), "needs pinned detection checkout"
    )
    def test_pinned_validator_and_inferencer_do_not_replace_nms(self):
        load_detection_backend()
        from ultralytics.models.yolo.detect import DetectionValidator
        from ultralytics.utils import nms

        validator = object.__new__(DetectionValidator)
        validator.args = SimpleNamespace(
            conf=0.001,
            iou=0.7,
            task="detect",
            single_cls=False,
            agnostic_nms=False,
            max_det=300,
        )
        validator.end2end = True
        validator.update_metrics = Mock()
        raw = Head().rows
        raw = torch.cat([raw, torch.tensor([[[0.0, 0.0, 1.0, 1.0, 0.1, 0.0]]])], dim=1)
        batch = {
            "official_predictions": (raw, None),
            "origin_image": [Image.new("RGB", (32, 16))],
            "img": torch.zeros(1, 3, 16, 32),
            "filenames": ["image.png"],
        }
        dataset = object.__new__(YOLO26Dataset)
        dataset.validator = validator
        dataset.model = Mock()
        dataset.model.loss.return_value = None, torch.tensor(1.0)
        dataset.loss_components = None
        dataset.task = "detect"
        infer = SimpleNamespace(
            detector=None,
            runtime=SimpleNamespace(platform="metax_cuda"),
            recipe={"iou": 0.7, "max_det": 300},
        )
        module = YOLO26Inference.__module__
        with (
            patch(
                module + ".official_model",
                return_value=SimpleNamespace(network=SimpleNamespace(end2end=True)),
            ),
            patch.object(
                torchvision.ops, "nms", side_effect=AssertionError("unexpected NMS")
            ) as sentinel,
        ):
            upstream = nms.non_max_suppression

            def observe(*args, **kwargs):
                self.assertIs(torchvision.ops.nms, sentinel)
                return upstream(*args, **kwargs)

            with (
                patch.object(nms, "non_max_suppression", observe),
                ThreadPoolExecutor(2) as pool,
            ):
                a = pool.submit(dataset.dump, batch)
                b = pool.submit(YOLO26Inference.map_back, infer, batch)
                self.assertEqual(a.result(), [])
                self.assertEqual(b.result()[0]["dt_bboxes"].shape, (2, 6))
            preds = validator.update_metrics.call_args.args[0][0]
            torch.testing.assert_close(preds["conf"], raw[0, :, 4])
            validator.postprocess = Mock(side_effect=ValueError("bad batch"))
            with self.assertRaisesRegex(ValueError, "bad batch"):
                dataset.dump(batch)
            self.assertIs(torchvision.ops.nms, sentinel)
            sentinel.assert_not_called()
