import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch

from up import extensions
from up.extensions.python.roi_align import RoIAlignFunction
from up.models.model_helper import ModelHelper
from up.platform import torch_native
from up.platform.ascend_npu.native_ops import NativeOps as AscendOps
from up.platform.cambricon_mlu.nms import naive_nms as mlu_naive_nms
from up.platform.cambricon_mlu.region_ops import _SplitRoIAlign, tv_roi_align
from up.tasks.det.models.postprocess.roi_predictor import RoiPredictor
from up.tasks.det.models.postprocess.roi_supervisor import build_roi_supervisor
from up.tasks.det.models.utils import matcher as matcher_module
from up.tasks.det.models.utils.bbox_helper import vanilla_bbox_iou_overlaps
from up.tasks.det.models.utils.box_sampler import KeepBatchRoiSampler
from up.tasks.det.plugins.faster_rcnn.postprocess import (
    BboxPost,
    BboxPredictor,
    FasterRoiPredictor,
)
from up.tasks.det.plugins.faster_rcnn.supervisors import (
    build_bbox_supervisor,
)
from up.tasks.det.plugins.pap.codec import THETA_DIMS
from up.tasks.det.plugins.pap.search import enable_pap
from up.utils.general.global_flag import ALIGNED_FLAG
from up.utils.general.yaml_loader import check_cfg, load_yaml

if find_spec("up.platform.cambricon_mlu._sampling") is not None:
    from up.platform.cambricon_mlu._sampling import randperm_prefix
else:
    randperm_prefix = None

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml"


def _baseline():
    with patch.dict(os.environ, RESNET50_PRETRAINED="unused.pth"):
        return load_yaml(CONFIG)


def _matcher_config():
    return {
        "type": "max_iou",
        "kwargs": {
            "positive_iou_thresh": 0.5,
            "negative_iou_thresh": 0.3,
            "ignore_iou_thresh": -1,
            "allow_low_quality_match": False,
        },
    }


def _test_nms(boxes, threshold):
    order = boxes[:, 4].argsort(descending=True)
    kept = []
    while order.numel():
        index = order[0]
        kept.append(index)
        if order.numel() == 1:
            break
        overlaps = vanilla_bbox_iou_overlaps(
            boxes[index : index + 1, :4], boxes[order[1:], :4]
        ).reshape(-1)
        order = order[1:][overlaps <= threshold]
    return torch.stack(kept).long()


def _grouped_nms_reference(boxes, ranks, threshold, limit):
    result = []
    for batch, scores in enumerate(ranks):
        for cls, row in enumerate(scores):
            ids = torch.where(row > 0)[0]
            if ids.numel():
                group = torch.cat((boxes[batch, ids], row[ids, None]), 1)
                keep = _test_nms(group, threshold)[:limit]
                result.extend((batch, cls, i) for i in ids[keep].tolist())
    return torch.tensor(result, dtype=torch.int32).reshape(-1, 3)


def _test_roi_align(
    features, rois, pooled_h, pooled_w, spatial_scale, sampling_ratio, pooled_mode
):
    outputs = []
    for roi in rois:
        batch = int(roi[0].item())
        x1, y1, x2, y2 = (roi[1:5] * spatial_scale).round().long().tolist()
        x1 = max(0, min(x1, features.shape[-1] - 1))
        y1 = max(0, min(y1, features.shape[-2] - 1))
        x2 = max(x1 + 1, min(x2 + 1, features.shape[-1]))
        y2 = max(y1 + 1, min(y2 + 1, features.shape[-2]))
        crop = features[batch : batch + 1, :, y1:y2, x1:x2]
        outputs.append(
            torch.nn.functional.adaptive_avg_pool2d(crop, (pooled_h, pooled_w))[0]
        )
    if not outputs:
        return features.new_empty((0, features.shape[1], pooled_h, pooled_w))
    return torch.stack(outputs)


class TestFasterRcnnTargets(unittest.TestCase):
    def test_sampler_preserves_indices_and_generator_state(self):
        sampler = KeepBatchRoiSampler(256, 0.5)
        target = torch.tensor([0] * 130 + [-2] * 8 + [-1] * 10000)
        with torch.random.fork_rng(devices=[]):
            before = torch.get_rng_state()
            positive = torch.randperm(130)[:128]
            negative = torch.randperm(10000)[:128] + 138
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            pos, neg = sampler.sample(target)
            self.assertTrue(torch.equal(pos, positive))
            self.assertTrue(torch.equal(neg, negative))
            self.assertTrue(torch.equal(torch.get_rng_state(), after))

    @unittest.skipIf(randperm_prefix is None, "optional MLU extension")
    def test_mlu_shuffle_prefix_respects_seed_and_advances_generator(self):
        with torch.random.fork_rng(devices=[]):
            for seed in (42, 43, 42):
                torch.manual_seed(seed)
                for n, k in [(257, 128), (8192, 1), (8193, 512), (257671, 128)]:
                    before = torch.get_rng_state()
                    generator = torch.Generator().set_state(before)
                    expected = torch.randperm(n, generator=generator)[:k]
                    self.assertTrue(torch.equal(randperm_prefix(n, k), expected))
                    self.assertFalse(torch.equal(torch.get_rng_state(), before))
            with self.assertRaises(RuntimeError):
                randperm_prefix(10, 11)

    def test_batch_encoding_preserves_image_order_and_empty_gt(self):
        common = {"matcher": _matcher_config(), "sampler": {"type": "keep_all"}}
        rpn = build_roi_supervisor(
            {
                "type": "rpn",
                "kwargs": dict(common, allowed_border=-1, return_pos_inds=True),
            }
        )
        norm = {"means": [0, 0, 0, 0], "stds": [0.1, 0.1, 0.2, 0.2]}
        roi = build_bbox_supervisor(
            {"type": "faster", "kwargs": dict(common, bbox_normalize=norm)}
        )
        anchor = torch.tensor([[3.0, 3.0, 13.0, 13.0]])
        batch = {
            "gt_bboxes": [
                torch.tensor([[4.0, 3.0, 14.0, 13.0, 2.0]]),
                torch.empty(0, 5),
                torch.tensor([[3.0, 2.0, 13.0, 12.0, 3.0]]),
            ],
            "image_info": [[20, 20, 1.0]] * 3,
            "dt_bboxes": torch.tensor(
                [[i, 3.0, 3.0, 13.0, 13.0, 0.9, 1.0] for i in range(3)]
            ),
        }
        with (
            patch.object(matcher_module, "cuda_memory_available", return_value=True),
            patch.object(ALIGNED_FLAG, "offset", 0),
        ):
            targets = rpn.get_targets([anchor], batch)
            _, rois, labels, offsets, weights = roi.get_targets(batch)
        self.assertEqual([x.tolist() for x in targets[4]], [[0], [], [0]])
        expected = torch.tensor(
            [[0.1, 0.0, 0.0, 0.0], [0.0] * 4, [0.0, -0.1, 0.0, 0.0]]
        )
        torch.testing.assert_close(targets[1][:, 0], expected)
        self.assertEqual(rois[:, 0].tolist(), [0.0, 0.0, 1.0, 2.0, 2.0])
        self.assertEqual(labels.tolist(), [2, 2, 0, 3, 3])
        torch.testing.assert_close(offsets[[0, 2, 3]], expected * 10)
        self.assertFalse(weights[2].any())

    def test_rpn_targets_use_up_native_coder(self):
        supervisor = build_roi_supervisor(
            {
                "type": "rpn",
                "kwargs": {
                    "allowed_border": -1,
                    "matcher": _matcher_config(),
                    "sampler": {"type": "keep_all"},
                },
            }
        )
        anchor = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        with (
            patch.object(matcher_module, "cuda_memory_available", return_value=True),
            patch.object(ALIGNED_FLAG, "offset", 0),
        ):
            targets = supervisor.get_targets(
                [anchor],
                {
                    "gt_bboxes": [torch.tensor([[1.0, 1.0, 11.0, 11.0, 1.0]])],
                    "image_info": [[20, 20, 1.0]],
                },
            )
        torch.testing.assert_close(targets[1][0, 0], torch.tensor([0.1, 0.1, 0.0, 0.0]))

    def test_roi_targets_apply_bbox_coder_std_once(self):
        supervisor = build_bbox_supervisor(
            {
                "type": "faster",
                "kwargs": {
                    "bbox_normalize": {
                        "means": [0, 0, 0, 0],
                        "stds": [0.1, 0.1, 0.2, 0.2],
                    },
                    "matcher": _matcher_config(),
                    "sampler": {"type": "keep_all"},
                },
            }
        )
        with (
            patch.object(matcher_module, "cuda_memory_available", return_value=True),
            patch.object(ALIGNED_FLAG, "offset", 0),
        ):
            targets = supervisor.get_targets(
                {
                    "dt_bboxes": torch.tensor([[0.0, 0.0, 0.0, 10.0, 10.0, 0.9, 1.0]]),
                    "gt_bboxes": [torch.tensor([[1.0, 1.0, 11.0, 11.0, 1.0]])],
                    "image_info": [[20, 20, 1.0]],
                }
            )
        torch.testing.assert_close(targets[3][0], torch.tensor([1.0, 1.0, 0.0, 0.0]))


class TestFasterRcnnPrediction(unittest.TestCase):
    def test_grouped_rpn_keeps_level_order_and_masks_padding(self):
        anchors = [
            torch.tensor(
                [[0.0, 0.0, 9.0, 9.0], [1.0, 1.0, 9.0, 9.0], [20.0, 1.0, 24.0, 8.0]]
            ),
            torch.tensor([[3.0, 4.0, 7.0, 8.0]]),
        ]
        predictions = [
            (
                torch.tensor([[[0.9], [0.8], [0.2]], [[0.2], [0.2], [0.3]]]),
                torch.zeros(2, 3, 4),
            ),
            (torch.tensor([[[0.77]], [[0.99]]]), torch.zeros(2, 1, 4)),
        ]
        info = [[32, 32], [25, 20]]
        for minimum in (0, 4):
            predictor = FasterRoiPredictor(
                0.0, 3, 2, minimum, nms={"type": "naive", "nms_iou_thresh": 0.5}
            )
            with patch.object(extensions, "naive_nms", _test_nms):
                expected = predictor.predict(anchors, predictions, info)
                with patch(
                    "up.tasks.det.plugins.faster_rcnn.postprocess._grouped_nms",
                    return_value=_grouped_nms_reference,
                ):
                    actual = predictor.predict(anchors, predictions, info)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_grouped_prefix_expands_and_checks_ties_at_cutoff(self):
        rois = torch.tensor(
            [
                [0.0, 0.0, 0.0, 8.0, 8.0],
                [0.0, 1.0, 1.0, 8.0, 8.0],
                [0.0, 20.0, 20.0, 28.0, 28.0],
                [0.0, 35.0, 0.0, 42.0, 9.0],
            ]
        )
        scores = torch.tensor(
            [[0.0, 0.99, 0.03], [0.0, 0.98, 0.02], [0.0, 0.86, 0.01], [0.0, 0.85, 0.01]]
        )
        offsets = torch.zeros(4, 12)
        info = [[64, 64]]
        cfg = dict(
            bbox_normalize={},
            bbox_score_thresh=0.0,
            top_n=2,
            nms={"type": "naive", "nms_iou_thresh": 0.5},
        )
        predictor = BboxPredictor(**cfg, pre_nms_candidates=2)
        ref = BboxPredictor(**cfg)
        for score, fallback in [(0.85, False), (0.86, True)]:
            scores[3, 1] = score
            with (
                patch.object(extensions, "naive_nms", _test_nms),
                patch(
                    "up.tasks.det.plugins.faster_rcnn.postprocess._grouped_nms",
                    return_value=_grouped_nms_reference,
                ),
            ):
                got = predictor._predict_prefix(rois, scores, offsets, info[0])
                self.assertEqual(got is None, fallback)
                args = (rois, (scores, offsets), info, 1)
                torch.testing.assert_close(
                    predictor.predict(*args), ref.predict(*args), rtol=0, atol=0
                )

    def test_rpn_fast_path_and_size_filter_fallback(self):
        anchors = torch.tensor(
            [[0.0, 0.0, 9.0, 9.0], [20.0, 20.0, 21.0, 21.0], [8.0, 5.0, 20.0, 17.0]]
        )
        scores = torch.tensor([[[0.3], [0.8], [0.4]], [[0.5], [0.5], [0.2]]])
        preds = (scores, torch.zeros(2, 3, 4))
        args = (anchors, preds, [[24, 24], [18, 18]], 9)
        with patch.object(extensions, "naive_nms", _test_nms):
            for minimum, indices in [(0, False), (3, False), (0, True)]:
                options = dict(
                    pre_nms_score_thresh=0.0,
                    pre_nms_top_n=3,
                    post_nms_top_n=2,
                    roi_min_size=minimum,
                    nms={"type": "naive", "nms_iou_thresh": 0.7},
                )
                expected = RoiPredictor(**options).single_level_predict(*args, indices)
                actual = FasterRoiPredictor(**options).single_level_predict(
                    *args, indices
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_detection_prefix_keeps_class_order_and_falls_back_on_ties(self):
        boxes = torch.tensor(
            [
                [0.0, 0.0, 0.0, 9.0, 9.0],
                [0.0, 1.0, 1.0, 9.0, 9.0],
                [0.0, 20.0, 20.0, 29.0, 29.0],
                [0.0, 40.0, 0.0, 49.0, 9.0],
            ]
        )
        scores = torch.tensor(
            [[0.0, 0.99, 0.96], [0.0, 0.98, 0.01], [0.0, 0.86, 0.02], [0.0, 0.85, 0.03]]
        )
        loc = torch.zeros(4, 12)
        cfg = dict(
            bbox_normalize={},
            bbox_score_thresh=0.0,
            top_n=3,
            nms={"type": "naive", "nms_iou_thresh": 0.5},
        )
        ref = BboxPredictor(**cfg)
        info = [[64, 64]]
        with patch.object(extensions, "naive_nms", _test_nms):
            # k=3 loses one detection to NMS. k=4 supplies enough survivors.
            for k, tie, fallback in [
                (3, False, True),
                (4, False, False),
                (4, True, True),
            ]:
                if tie:
                    scores[3, 1] = scores[2, 1]
                predictor = BboxPredictor(**cfg, pre_nms_candidates=k)
                prefix = predictor._predict_prefix(boxes, scores, loc, info[0])
                self.assertEqual(prefix is None, fallback)
                args = (boxes, (scores, loc), info, 1)
                expected = ref.predict(*args)["dt_bboxes"]
                actual = predictor.predict(*args)["dt_bboxes"]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_split_roi_align_matches_single_forward_and_backward(self):
        x = torch.randn(2, 3, 12, 12, requires_grad=True)
        rois = torch.tensor(
            [[0.0, 1.0, 0.0, 8.0, 7.0], [1.0, 0.0, 2.0, 6.0, 9.0]]
        ).repeat(129, 1)
        expected = tv_roi_align(x, rois, (7, 7), 1.0, 0, False)
        actual = _SplitRoIAlign.apply(x, rois, 7, 7, 1.0, 0, False)
        grad = torch.randn_like(actual)
        ref_grad = torch.autograd.grad(expected, x, grad)[0]
        actual_grad = torch.autograd.grad(actual, x, grad)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, ref_grad, rtol=0, atol=0)

    def test_ascend_overlap_matches_inclusive_box_reference(self):
        ops = AscendOps("ascend_npu")
        # Include extra columns, one-pixel boxes, fractional coordinates and disjoint pairs.
        a = torch.tensor(
            [[0, 0, 0, 0, 1], [1.5, 1, 4, 6, 0], [10, 8, 13, 9, 2]],
            dtype=torch.float32,
            requires_grad=True,
        )
        b = torch.tensor([[0.0, 0, 3, 3], [2, 1, 6, 1]])
        for mode in ("IoU", "IoF", "IoS"):
            for x, y in ((a, b), (a[:0], b), (a, b[:0]), (b, a)):
                actual = ops.overlap(x, y, mode)
                expected = torch_native.overlap(x, y, mode)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertFalse(actual.requires_grad)
        with self.assertRaises(ValueError):
            ops.overlap(a, b, "unknown")

    def test_ascend_empty_regions_keep_gradient_and_index_contract(self):
        ops = AscendOps("ascend_npu")
        features = torch.randn(2, 4, 8, 8, requires_grad=True)
        rois = torch.empty((0, 5))
        result = ops.roi_align(features, rois, 7, 7, 0.25, 0, "AVG", aligned=False)
        self.assertEqual(tuple(result.shape), (0, 4, 7, 7))
        result.sum().backward()
        torch.testing.assert_close(features.grad, torch.zeros_like(features))
        kept = ops.naive_nms(rois, 0.7, offset=1)
        torch.testing.assert_close(kept, torch.empty(0, dtype=torch.long))

    def test_presorted_nms_preserves_order_offset_and_empty_inputs(self):
        # Inclusive IoU is 1/2, continuous IoU is 1/3. Scores must not reorder ties.
        dets = torch.tensor([[0, 0, 2, 2, 0.8], [1, 0, 3, 2, 0.8], [8, 4, 9, 7, 0.1]])
        original = dets.clone()
        for offset in (0, 1):
            for threshold in (0.4, 0.5):
                for batch in (dets, dets[:1], dets[:0]):
                    expected = torch_native.naive_nms(batch, threshold, offset=offset)
                    actual = mlu_naive_nms(batch, threshold, offset=offset)
                    torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(dets, original)

    def test_class_scores_are_sorted_before_native_nms(self):
        predictor = BboxPredictor(
            bbox_normalize={"means": [0] * 4, "stds": [1] * 4},
            bbox_score_thresh=0.0,
            top_n=100,
            nms={"type": "naive", "nms_iou_thresh": 0.5},
        )
        rois = torch.tensor([[0.0, 1, 1, 10, 10], [0.0, 1, 1, 10, 10]])
        scores = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
        # UP's native NMS takes the first box when both boxes coincide.
        with patch.object(
            extensions, "naive_nms", return_value=torch.tensor([0])
        ) as nms:
            output = predictor.predict(
                rois, (scores, torch.zeros(2, 8)), [[16, 16, 1]], 1
            )
        torch.testing.assert_close(
            nms.call_args.args[0][:, 4], torch.tensor([0.9, 0.2])
        )
        torch.testing.assert_close(
            output["dt_bboxes"][:, 5:], torch.tensor([[0.9, 1.0]])
        )

    def test_roi_regression_normalizes_over_all_sampled_rois(self):
        post = BboxPost(_baseline()["net"][-1]["kwargs"]["cfg"])
        # Recovery reverses the FPN order. Only the first sample is foreground.
        data = {
            "bbox_preds": (
                torch.zeros(2, 2),
                torch.tensor([[0.0] * 8, [0.0] * 4 + [1.0] * 4]),
            ),
            "recover_inds": torch.tensor([1, 0]),
            "rois": torch.zeros(2, 5),
            "cls_target": torch.tensor([1, 0]),
            "loc_target": torch.zeros(2, 4),
            "loc_weight": torch.tensor([[1.0] * 4, [0.0] * 4]),
            "sample_record": [],
        }
        self.assertEqual(post(data)["BboxNet.loc_loss"].item(), 2.0)

    def test_build_without_pap_or_search(self):
        command = """
import sys
sys.modules['up.tasks.det.plugins.pap'] = None
sys.modules['up.tasks.det.models.losses.parameterized_ap'] = None
import up.__main__
from up.models.model_helper import ModelHelper
from up.utils.general.yaml_loader import load_yaml
model = ModelHelper(load_yaml(sys.argv[2])['net'])
assert model.bbox_head.fc_rcnn_cls.out_features == 81
assert not any('pap' in k or 'reg_weight' in k for k in model.state_dict())
assert 'up.search.ppo' not in sys.modules
assert not any('pap.search' in k for k in sys.modules)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", command, "train", str(CONFIG)],
            check=True,
            cwd=REPO_ROOT,
            env={**os.environ, "RESNET50_PRETRAINED": "unused.pth"},
        )

    def test_check_cfg_keeps_roi_classes_separate_from_rpn(self):
        config = check_cfg(_baseline())
        modules = {module["name"]: module["kwargs"] for module in config["net"]}
        self.assertEqual(modules["roi_head"]["num_anchors"], 3)
        self.assertEqual(modules["rpn_post_process"]["num_classes"], 2)
        self.assertEqual(modules["bbox_head"]["num_classes"], 81)


class TestFasterRcnnIntegration(unittest.TestCase):
    def test_base_train_backward_and_eval_prediction(self):
        self._check_model(False)

    def test_pap_train_backward_and_eval_prediction(self):
        self._check_model(True)

    def _check_model(self, pap):
        config = _baseline()
        if pap:
            config = enable_pap(config, [0.5] * THETA_DIMS)
        aligned = config["runtime"]["aligned"]
        modules = {module["name"]: module for module in config["net"]}
        rpn_cfg = modules["rpn_post_process"]["kwargs"]["cfg"]
        for phase in ("train", "test"):
            predictor = rpn_cfg[phase]["roi_predictor"]["kwargs"]
            predictor["pre_nms_top_n"] = 64
            predictor["post_nms_top_n"] = 16
            predictor["merger"]["kwargs"]["top_n"] = 16

        torch.manual_seed(0)
        model = ModelHelper(config["net"]).cpu().train()
        image = torch.rand((1, 3, 128, 128))
        training_input = {
            "image": image,
            "image_info": [[128, 128, 1.0]],
            "gt_bboxes": [torch.tensor([[20.0, 20.0, 80.0, 80.0, 1.0]])],
            "gt_ignores": [None],
        }
        with (
            patch.object(extensions, "naive_nms", _test_nms),
            patch.object(RoIAlignFunction, "apply", side_effect=_test_roi_align),
            patch.object(matcher_module, "cuda_memory_available", return_value=True),
            patch.object(ALIGNED_FLAG, "aligned", aligned),
            patch.object(ALIGNED_FLAG, "offset", int(not aligned)),
        ):
            output = model(training_input)
            losses = {
                key: value
                for key, value in output.items()
                if torch.is_tensor(value) and value.ndim == 0 and key.endswith("loss")
            }
            expected = (
                {"RPN.pap_loss", "BboxNet.pap_loss"}
                if pap
                else {
                    "RPN.cls_loss",
                    "RPN.loc_loss",
                    "BboxNet.cls_loss",
                    "BboxNet.loc_loss",
                }
            )
            self.assertEqual(set(losses), expected)
            total_loss = sum(losses.values())
            self.assertTrue(torch.isfinite(total_loss))
            total_loss.backward()

            parameters = dict(model.named_parameters())
            for name in (
                "roi_head.conv_cls.weight",
                "roi_head.conv_loc.weight",
                "bbox_head.fc_rcnn_cls.weight",
                "bbox_head.fc_rcnn_loc.weight",
            ):
                gradient = parameters[name].grad
                self.assertIsNotNone(gradient)
                self.assertGreater(gradient.abs().sum().item(), 0)

            model.eval()
            prediction = model({"image": image, "image_info": [[128, 128, 1.0]]})
            self.assertEqual(prediction["dt_bboxes"].shape[1], 7)
            self.assertTrue(torch.isfinite(prediction["dt_bboxes"]).all())


if __name__ == "__main__":
    unittest.main()
