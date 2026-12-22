import unittest

import torch

from up.tasks.det.models.losses.parameterized_ap import (
    ParameterizedAPLoss,
    box_quality,
    scale_gradient,
)
from up.tasks.det.plugins.pap.postprocess import PAPBboxPost


def _linear(values, curve):
    knots, outputs = curve[0::2], curve[1::2]
    indices = (
        (values[..., None] > knots).sum(-1) + (knots == 0).sum() * (values == 0) - 1
    )
    indices = indices.clamp(0, len(knots) - 2)
    return outputs[indices] + (outputs[indices + 1] - outputs[indices]) / (
        knots[indices + 1] - knots[indices]
    ) * (values - knots[indices])


def _author_reference(logits, quality, labels, curves, num_topk):
    positive = labels == 1
    pos_logits = logits[positive]
    pos_quality = quality[positive]
    valid = labels != -1
    all_logits = logits[valid]
    all_quality = quality[valid]
    if all_logits.numel() > num_topk:
        all_logits, indices = all_logits.topk(num_topk)
        all_quality = all_quality[indices]
    difference = all_logits[:, None] - pos_logits[None, :]
    normalized = (difference / 2 + 0.5).clamp(0, 1)
    h1 = _linear(normalized, curves[4]).detach()
    h2 = _linear(normalized, curves[0])
    i2 = _linear(all_quality, curves[1])[:, None]
    i3 = _linear(pos_quality, curves[2])[None, :]
    i1 = _linear(pos_quality, curves[3])
    return (1 - i1 + (h2 * (1 - i2) * i3).sum(0) / h1.sum(0)).sum() / (
        pos_logits.numel() + 1e-8
    )


def _curves():
    curve = [0.0, 0.0, 0.15, 0.04, 0.35, 0.2, 0.6, 0.55, 0.85, 0.92, 1.0, 1.0]
    return [curve, curve, curve, curve, curve]


class TestParameterizedAP(unittest.TestCase):
    def test_matches_author_forward_and_gradients(self):
        logits = torch.tensor(
            [-0.8, 0.2, 0.7, 0.55, -0.1, 0.3, 0.15, 0.45],
            dtype=torch.float64,
            requires_grad=True,
        )
        quality = torch.tensor(
            [0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.35],
            dtype=torch.float64,
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 0, 1, 0, 0, 1, -1])
        curves = torch.tensor(_curves(), dtype=torch.float64)
        loss = ParameterizedAPLoss(ctrl_points=curves, num_topk=6)
        actual = loss(logits, labels, quality)
        expected = _author_reference(logits, quality, labels, curves, 6)
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual, (logits, quality), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (logits, quality))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_ignore_and_no_positive_are_finite(self):
        loss = ParameterizedAPLoss(ctrl_points=_curves())
        logits = torch.tensor([0.2, -0.3, 0.8], requires_grad=True)
        quality = torch.tensor([0.1, 0.4, 0.7], requires_grad=True)
        value = loss(logits, torch.tensor([-1, -1, -1]), quality)
        self.assertEqual(value.item(), 0.0)
        value.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
        torch.testing.assert_close(quality.grad, torch.zeros_like(quality))

    def test_empty_and_chunked_inputs(self):
        loss = ParameterizedAPLoss(ctrl_points=_curves(), positive_chunk_size=1)
        empty_scores = torch.empty(0, requires_grad=True)
        empty_quality = torch.empty(0, requires_grad=True)
        empty = loss(empty_scores, torch.empty(0, dtype=torch.long), empty_quality)
        empty.backward()
        self.assertEqual(empty.item(), 0.0)

        scores = torch.tensor(
            [-0.8, 0.2, 0.7, 0.55, -0.1, 0.3, 0.15, 0.45],
            dtype=torch.float64,
            requires_grad=True,
        )
        quality = torch.tensor(
            [0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.35],
            dtype=torch.float64,
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 0, 1, 0, 0, 1, -1])
        actual = loss(scores, labels, quality)
        expected = _author_reference(
            scores,
            quality,
            labels,
            torch.tensor(_curves(), dtype=torch.float64),
            100000,
        )
        torch.testing.assert_close(actual, expected)

    def test_box_quality_keeps_box_gradients(self):
        predicted = torch.tensor([[1.0, 1.0, 5.0, 5.0]], requires_grad=True)
        target = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        quality = box_quality(predicted, target, "giou")
        quality.sum().backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(predicted.grad.abs().sum().item(), 0.0)

    def test_rejects_non_finite_values(self):
        loss = ParameterizedAPLoss(ctrl_points=_curves())
        with self.assertRaises(ValueError):
            loss(torch.tensor([float("nan")]), torch.tensor([1]), torch.tensor([0.5]))

    def test_gradient_scale_only_changes_scaled_branch(self):
        cls = torch.tensor([0.4], requires_grad=True)
        loc = torch.tensor([0.7], requires_grad=True)
        (cls + scale_gradient(loc, 3.0)).sum().backward()
        self.assertEqual(cls.grad.item(), 1.0)
        self.assertEqual(loc.grad.item(), 3.0)


class TestPAPBboxPost(unittest.TestCase):
    def test_only_roi_regression_gradients_are_scaled(self):
        loss, cls, box = self._measure(1.0)
        scaled_loss, scaled_cls, scaled_box = self._measure(3.0)
        torch.testing.assert_close(loss, scaled_loss)
        torch.testing.assert_close(cls, scaled_cls)
        torch.testing.assert_close(3 * box, scaled_box)

    def _measure(self, scale):
        curve = [
            0.0,
            0.0,
            0.15,
            0.04,
            0.35,
            0.2,
            0.6,
            0.55,
            0.85,
            0.92,
            1.0,
            1.0,
        ]
        post = PAPBboxPost(
            {
                "cls_loss": {"type": "sigmoid_cross_entropy"},
                "loc_loss": {"type": "l1_loss"},
                "pap_loss": {
                    "type": "parameterized_ap",
                    "kwargs": {"ctrl_points": [curve] * 5},
                },
                "reg_weight": scale,
                "reg_input": "giou",
                "bbox_normalize": {
                    "means": [0, 0, 0, 0],
                    "stds": [0.1, 0.1, 0.2, 0.2],
                },
                "bbox_predictor": {
                    "type": "faster",
                    "kwargs": {
                        "bbox_normalize": {"means": [0] * 4, "stds": [1] * 4},
                        "bbox_score_thresh": 0,
                        "nms": {"type": "naive"},
                        "top_n": 100,
                    },
                },
            }
        )
        post.train()
        scores = torch.tensor([[0.8, -0.4], [0.1, 0.3]], requires_grad=True)
        locations = torch.zeros((2, 8), requires_grad=True)
        output = post(
            {
                "bbox_preds": (scores, locations),
                "recover_inds": torch.arange(2),
                "rois": torch.tensor(
                    [[0.0, 0.0, 0.0, 10.0, 10.0], [0.0, 2.0, 2.0, 8.0, 8.0]]
                ),
                "cls_target": torch.tensor([1, 0]),
                "gt_bboxes": [torch.tensor([[1.0, 1.0, 11.0, 11.0, 1.0]])],
                "sample_record": [(torch.tensor([0]), torch.tensor([0]))],
                "image_info": [[20, 20, 1.0]],
            }
        )
        output["BboxNet.pap_loss"].backward()
        self.assertGreater(scores.grad.abs().sum().item(), 0)
        self.assertGreater(locations.grad.abs().sum().item(), 0)
        return output["BboxNet.pap_loss"].detach(), scores.grad, locations.grad


if __name__ == "__main__":
    unittest.main()
