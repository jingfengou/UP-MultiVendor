"""PAP's five searched piecewise-linear functions, without detector dependencies.

Adapted from the authors' mmdet/models/losses/paploss.py (Apache-2.0).
The H1 rank normalizer is deliberately detached as in their implementation.
"""

import torch
from torch import nn

from up.runtime import get_runtime
from up.utils.general.registry_factory import LOSSES_REGISTRY

CURVE_ORDER = ("H2", "I2", "I3", "I1", "H1")


class _ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale):
        ctx.scale = scale
        return value

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.scale, None


def scale_gradient(value, scale):
    return _ScaleGradient.apply(value, scale)


def linear_interpolate(x, curve):
    """Match the author's left-segment choice, including repeated end knots."""
    knots, values = curve[0::2], curve[1::2]
    index = (x[..., None] > knots).sum(-1) + (knots == 0).sum() * (x == 0) - 1
    index = index.clamp(0, len(knots) - 2)
    width = knots[index + 1] - knots[index]
    # A sampled boundary can create duplicate knots. Choose its finite limit.
    slope = (values[index + 1] - values[index]) / width.clamp_min(
        torch.finfo(x.dtype).eps
    )
    return values[index] + slope * (x - knots[index])


def _coefficients(curves):
    # H1 and H2 both use left intervals, including repeated zero knots.
    points = curves.reshape(-1, 6, 2)
    left = points[:, :-1]
    delta = points[:, 1:] - left
    slope = delta[..., 1] / delta[..., 0].clamp_min(torch.finfo(curves.dtype).eps)
    return torch.cat((left[..., 0], left[..., 1], slope), dim=1).contiguous()


def _rank_coefficients(curves):
    return _coefficients(torch.stack((curves[4], curves[0])))


class _RankCurves(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficients, kernel):
        h1, h2, slope = kernel(x.contiguous(), coefficients)
        ctx.save_for_backward(slope)
        ctx.mark_non_differentiable(h1)
        ctx.set_materialize_grads(False)
        return h1, h2

    @staticmethod
    def backward(ctx, ignored, grad):
        (slope,) = ctx.saved_tensors
        return grad * slope, None, None


def box_quality(predicted, target, kind="giou"):
    """Aligned continuous-coordinate quality, with geometry gradients retained."""
    if predicted.shape != target.shape or predicted.shape[-1] != 4:
        raise ValueError("PAP quality expects matching [N,4] boxes")
    if kind == "l1":
        return (1 - (predicted - target).abs().sum(-1)).clamp(0, 1)
    if kind not in ("iou", "giou"):
        raise ValueError("PAP reg_input must be iou, giou or l1")
    lt = torch.maximum(predicted[:, :2], target[:, :2])
    rb = torch.minimum(predicted[:, 2:], target[:, 2:])
    intersection = (rb - lt).clamp_min(0).prod(-1)
    a = (predicted[:, 2:] - predicted[:, :2]).clamp_min(0).prod(-1)
    b = (target[:, 2:] - target[:, :2]).clamp_min(0).prod(-1)
    union = (a + b - intersection).clamp_min(1e-7)
    iou = intersection / union
    if kind == "iou":
        return iou
    enclosing = (
        (
            torch.maximum(predicted[:, 2:], target[:, 2:])
            - torch.minimum(predicted[:, :2], target[:, :2])
        )
        .clamp_min(0)
        .prod(-1)
        .clamp_min(1e-7)
    )
    return (iou - (enclosing - union) / enclosing + 1) / 2


@LOSSES_REGISTRY.register("parameterized_ap")
class ParameterizedAPLoss(nn.Module):
    """Inputs have equal shapes. Labels are positive=1, negative=0, ignore=-1."""

    def __init__(
        self,
        ctrl_points=None,
        num_topk=100000,
        loss_weight=1.0,
        positive_chunk_size=128,
    ):
        super().__init__()
        if ctrl_points is None:
            ctrl_points = [
                [0.0, 0.0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 1.0, 1.0]
            ] * 5
        points = torch.as_tensor(ctrl_points, dtype=torch.float32)
        if points.shape != (5, 12) or not torch.isfinite(points).all():
            raise ValueError(
                "PAP requires five finite curves with six xy control points"
            )
        xy = points.reshape(5, 6, 2)
        if (
            not (xy[:, 0] == 0).all()
            or not (xy[:, -1] == 1).all()
            or (xy[:, 1:] < xy[:, :-1]).any()
        ):
            raise ValueError("PAP curves must be monotone from (0,0) to (1,1)")
        if int(num_topk) < 1 or positive_chunk_size < 1:
            raise ValueError("PAP topk and chunk size must be positive")
        self.register_buffer("ctrl_points", points)
        self.num_topk = int(num_topk)
        self.loss_weight = float(loss_weight)
        self.positive_chunk_size = int(positive_chunk_size)

    def forward(self, scores, labels, quality, valid_mask=None):
        if scores.shape != labels.shape or scores.shape != quality.shape:
            raise ValueError("PAP scores, labels and quality must have equal shapes")
        if valid_mask is not None:
            labels = labels.masked_fill(~valid_mask.expand_as(labels), -1)
        if not torch.isfinite(scores).all() or not torch.isfinite(quality).all():
            raise ValueError("PAP received non-finite scores or quality")
        if ((labels != -1) & (labels != 0) & (labels != 1)).any():
            raise ValueError("PAP labels must be -1, 0 or 1")
        # Keep AMP geometry/ranking in FP32, while preserving double precision tests.
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores, quality = scores.float(), quality.float()
        # Reuse integer indices for both gathers and their backward passes.
        scores = scores.reshape(-1)
        labels = labels.reshape(-1)
        quality = quality.reshape(-1)
        positive = (labels == 1).nonzero().flatten()
        pos_scores, pos_quality = scores[positive], quality[positive]
        if pos_scores.numel() == 0:
            return (scores.sum() + quality.sum()) * 0
        if (labels == -1).any():
            valid = (labels != -1).nonzero().flatten()
            selected, selected_quality = scores[valid], quality[valid]
        else:
            selected, selected_quality = scores, quality
        if selected.numel() > self.num_topk:
            selected, index = selected.topk(self.num_topk)
            selected_quality = selected_quality[index]
        curves = self.ctrl_points.to(scores)
        kernel = None
        if (
            scores.device.type in ("cuda", "mlu")
            and scores.dtype == torch.float32
            and not curves.requires_grad
        ):
            kernel = getattr(get_runtime().native_ops, "pap_rank", None)
        if (
            kernel is not None
            and scores.device.type == "mlu"
            and selected_quality.dtype == torch.float32
            and selected_quality.numel() <= 2**31 - 2**20 - 1
            and getattr(get_runtime().native_ops, "pap_quality_curves", False)
        ):
            # The second output carries the derivative. Adjacent pairs reuse
            # the same five slopes and the BANG C left-knot convention.
            coeff = _coefficients(curves)
            coefficients = torch.stack((coeff[4], coeff[0]))
            i2 = _RankCurves.apply(selected_quality, coeff[:2], kernel)[1][:, None]
            i3 = _RankCurves.apply(pos_quality, coeff[1:3], kernel)[1]
            i1 = _RankCurves.apply(pos_quality, coeff[2:4], kernel)[1]
        else:
            if kernel is not None:
                coefficients = _rank_coefficients(curves)
            i2 = linear_interpolate(selected_quality, curves[1])[:, None]
            i3 = linear_interpolate(pos_quality, curves[2])
            i1 = linear_interpolate(pos_quality, curves[3])
        total = scores.new_zeros(())
        for start in range(0, pos_scores.numel(), self.positive_chunk_size):
            end = start + self.positive_chunk_size
            diff = ((selected[:, None] - pos_scores[None, start:end]) / 2 + 0.5).clamp(
                0, 1
            )
            if kernel is None or diff.numel() > 2**31 - 2**20 - 1:
                h1 = linear_interpolate(diff, curves[4]).detach()
                h2 = linear_interpolate(diff, curves[0])
            else:
                h1, h2 = _RankCurves.apply(diff, coefficients, kernel)
            numerator = (h2 * (1 - i2) * i3[None, start:end]).sum(0)
            total = total + (1 - i1[start:end] + numerator / (h1.sum(0) + 1e-8)).sum()
        return total / (pos_scores.numel() + 1e-8) * self.loss_weight
