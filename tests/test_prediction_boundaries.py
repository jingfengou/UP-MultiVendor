import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from up.apis.evaluation import score_coco, score_imagenet
from up.apis.inference import BaseInference
from up.commands.eval import Eval
from up.runner.base_runner import BaseRunner
from up.tasks.det.plugins.detr.data.data_builder import DetrDataset
from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.utils.general.registry_factory import EVALUATOR_REGISTRY
from up.utils.general.vis_helper import PLTVisualizer


class PredictionBoundaries(unittest.TestCase):
    def test_eval_discovers_registered_file_scorers(self):
        class PluginEvaluator:
            score_predictions = Mock(return_value={"accuracy": 0.75})

        with patch.dict(EVALUATOR_REGISTRY):
            EVALUATOR_REGISTRY.register("custom_accuracy", PluginEvaluator)
            root = argparse.ArgumentParser()
            Eval().add_subparser("eval", root.add_subparsers())
            opts = ["--predictions", "pred.jsonl", "--annotations", "labels.json"]
            args = root.parse_args(["eval", "custom_accuracy", *opts])
            with patch("builtins.print") as printed:
                args.run(args)
            PluginEvaluator.score_predictions.assert_called_once_with(
                "pred.jsonl", "labels.json"
            )
            self.assertEqual(json.loads(printed.call_args.args[0]), {"accuracy": 0.75})
            for name in ("coco", "COCO", "imagenet"):
                self.assertTrue(callable(root.parse_args(["eval", name, *opts]).score))

    def test_directory_uses_real_batches_and_preserves_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["a/one.jpg", "b/one.jpg", "b/two.jpg"]
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            inference = object.__new__(BaseInference)
            inference.image_path = str(root)
            inference.output_path = root / "results.jsonl"
            inference.vis_dir = None
            inference.batch_size = 2
            inference.task_type = "cls"
            inference.fetch = Mock(side_effect=lambda paths: paths)
            inference.detector = Mock(
                side_effect=lambda paths: {
                    "scores": torch.tensor([[0.8, 0.1, 0.05, 0.03, 0.02]] * len(paths))
                }
            )
            inference.predict()
            self.assertEqual(
                [len(call.args[0]) for call in inference.detector.call_args_list],
                [2, 1],
            )
            saved = inference.output_path.read_text()
            self.assertEqual(
                [json.loads(line)["file_name"] for line in saved.splitlines()], names
            )
            labels = root / "val.txt"
            labels.write_text("b/one.jpg 1\nb/two.jpg 2\na/one.jpg 0\n")
            metrics = score_imagenet(inference.output_path, labels)
            self.assertAlmostEqual(metrics["top1"], 100 / 3, places=4)
            self.assertEqual(metrics["top5"], 100)
            inference.detector.side_effect = [
                {"scores": torch.ones((2, 5))},
                RuntimeError("failed"),
            ]
            with self.assertRaisesRegex(RuntimeError, "failed"):
                inference.predict()
            self.assertEqual(inference.output_path.read_text(), saved)

    def test_coco_score_checks_coverage_including_empty_detections(self):
        with tempfile.TemporaryDirectory() as tmp:
            predictions, annotations = Path(tmp) / "pred.jsonl", Path(tmp) / "gt.json"
            annotations.write_text(
                json.dumps(
                    {
                        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2)],
                        "categories": [{"id": 7, "name": "object"}],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 2,
                                "category_id": 7,
                                "iscrowd": 0,
                                "bbox": [1, 2, 10, 10],
                                "area": 100,
                            }
                        ],
                    }
                )
            )
            empty = {
                "file_name": "1.jpg",
                "class_id_space": "coco_category_id",
                "detections": [],
            }
            hit = {
                "file_name": "2.jpg",
                "class_id_space": "foreground_1based",
                "detections": [{"class_id": 1, "score": 0.98, "bbox": [1, 2, 10, 10]}],
            }
            for records, error in (
                ([hit], "Missing predictions"),
                ([empty, hit, empty], "Duplicate"),
                ([dict(empty, file_name="unknown.jpg")], "no matching annotation"),
            ):
                predictions.write_text("\n".join(map(json.dumps, records)))
                with self.assertRaisesRegex(ValueError, error):
                    score_coco(predictions, annotations)
            predictions.write_text("\n".join(map(json.dumps, [hit, empty])))
            self.assertAlmostEqual(score_coco(predictions, annotations)["bbox.AP"], 1)
            hit["detections"] = []
            predictions.write_text("\n".join(map(json.dumps, [empty, hit])))
            self.assertEqual(score_coco(predictions, annotations)["bbox.AP"], 0)

    def test_detection_renderer_writes_image_without_visible_boxes(self):
        image = np.full((32, 32, 3), [20, 90, 160], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            renderer = PLTVisualizer(vis_dir=directory, ext="png")
            for name, boxes in (
                ("empty", np.empty((0, 5))),
                ("below_threshold", np.array([[1, 1, 20, 20, 0.1]])),
            ):
                with self.subTest(name=name):
                    renderer.vis(image, boxes, np.zeros(len(boxes), dtype=int), name)
                    with Image.open(Path(directory, name + ".png")) as result:
                        np.testing.assert_array_equal(result.convert("RGB"), image)

    def test_predict_image_needs_no_evaluator_or_renderer(self):
        predictor = object.__new__(BaseInference)
        predictor.fetch = Mock(return_value=torch.ones(1, 2))
        predictor.detector = torch.nn.Linear(2, 2)
        predictor.task_type = "cls"
        result = predictor.predict_image(Path("image.jpg"))
        predictor.fetch.assert_called_once_with(["image.jpg"])
        self.assertEqual(result.shape, (1, 2))
        self.assertFalse(result.requires_grad)

    def test_raw_detr_forward_with_labels_only_decodes_predictions(self):
        model = OfficialDetr.__new__(OfficialDetr)
        torch.nn.Module.__init__(model)
        model.deploy = False
        model.detector = torch.nn.Identity()
        model.criterion = Mock()
        model.postprocessors = {"bbox": Mock(return_value=["box"])}
        target = {
            "image_id": torch.tensor(7),
            "orig_size": torch.tensor([10, 20]),
            "labels": torch.tensor([1]),
        }
        batch = {"samples": {"pred_logits": torch.randn(1, 3)}, "targets": [target]}
        output = model.eval()(batch)
        model.criterion.assert_not_called()
        dataset = DetrDataset([])
        dataset.criterion = model.criterion
        dataset.evaluator = Mock()
        dataset.update_metrics({**batch, **output})
        model.criterion.assert_called_once_with(batch["samples"], batch["targets"])
        dataset.evaluator.update.assert_called_once_with({7: "box"})

    def test_consumer_failure_restores_frozen_layers_and_ema(self):
        runner = object.__new__(BaseRunner)
        runner.model = torch.nn.Sequential(torch.nn.BatchNorm1d(2)).train()
        runner.model[0].eval()
        runner.ema = SimpleNamespace(model=torch.nn.Linear(2, 2))
        runner.device = torch.device("cpu")
        runner.data_loaders = {"test": SimpleNamespace(get_epoch_size=lambda: 1)}
        runner.get_batch = Mock(return_value=torch.ones(1, 2))
        runner.forward_eval = runner.forward_model

        def consume(result):
            self.assertFalse(result.requires_grad)
            self.assertFalse(runner.model.training)
            self.assertFalse(runner.ema.model.training)
            raise ValueError("consumer failed")

        with self.assertRaisesRegex(ValueError, "consumer failed"):
            runner.predict_batches(consume)
        self.assertTrue(runner.model.training)
        self.assertFalse(runner.model[0].training)
        self.assertTrue(runner.ema.model.training)
        self.assertFalse(runner._evaluating_batches)

    def test_streaming_evaluation_uses_metric_consumer_and_restores_dtype(self):
        dataset = Mock()
        dataset.evaluate.return_value = {"top1": 1.0}
        runner = object.__new__(BaseRunner)
        runner.device = torch.device("cpu")
        runner.model = torch.nn.Identity()
        runner.ema = None
        runner.execution = {}
        runner.data_loaders = {
            "test": SimpleNamespace(dataset=dataset, get_epoch_size=lambda: 1)
        }
        runner.training = False
        runner.results_dir = "."
        runner.get_batch = Mock(return_value=torch.tensor(1))
        runner._hooks = Mock()
        self.assertEqual(runner.evaluate(), {"top1": 1.0})
        dataset.dump.assert_not_called()
        dataset.update_metrics.assert_called_once()
        dataset.finish_evaluation.assert_called_once()
        dataset.evaluate.assert_called_once_with(None, None)
        dataset.update_metrics.side_effect = ValueError("invalid prediction")
        with self.assertRaisesRegex(ValueError, "invalid prediction"):
            runner.evaluate()
        self.assertEqual(dataset.restore_evaluation_dtype.call_count, 2)
        self.assertEqual(dataset.evaluate.call_count, 1)

    def test_saving_predictions_preserves_other_run_artifacts(self):
        runner = object.__new__(BaseRunner)
        runner.config = {"saver": {"save_result": True}}
        rows = [[[{"image_id": 1}]]]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "_inference", return_value=rows),
        ):
            runner.results_dir = tmp
            previous = Path(tmp) / "metrics.json"
            previous.write_text("[]")
            path, collected = runner.inference()
            self.assertIs(collected, rows)
            self.assertEqual(json.loads(Path(path).read_text()), {"image_id": 1})
            self.assertEqual(previous.read_text(), "[]")
