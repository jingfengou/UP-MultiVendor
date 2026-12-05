"""Autograd bindings for Softmax Focal and Cross Focal."""

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from . import focal_ops as reference
from .cpp_ops import _enabled, _extension, _focal_inputs


class _Focal(Function):
    @staticmethod
    def forward(ctx, preds, targets, weight, gamma, alpha, table):
        ctx.save_for_backward(preds, targets, weight, table)
        ctx.parameters = gamma, alpha
        return _extension().focal_extra(
            preds, targets, weight, gamma, alpha, table, None
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        preds, targets, weight, table = ctx.saved_tensors
        dx = _extension().focal_extra(
            preds, targets, weight, *ctx.parameters, table, grad
        )
        return dx, None, None, None, None, None


def softmax_focal(preds, targets, weight_pos, gamma, alpha, num_classes):
    if not (
        _enabled("softmax_focal")
        and _focal_inputs(preds, targets, weight_pos)
        and num_classes <= 4096
    ):
        return reference.softmax_focal(
            preds, targets, weight_pos, gamma, alpha, num_classes
        )
    if preds.shape[-1] != num_classes:
        raise ValueError("Incorrect softmax-focal class count")
    return _Focal.apply(preds, targets, weight_pos, gamma, alpha, None)


def cross_focal(
    preds, targets, weight_pos, gamma, alpha, num_classes, gt_class_to_avoid, reduction
):
    if not (
        _enabled("cross_focal")
        and _focal_inputs(preds, targets, weight_pos)
        and num_classes <= 4096
        and gt_class_to_avoid.device == preds.device
        and gt_class_to_avoid.dtype == torch.int32
        and 0 < gt_class_to_avoid.numel() <= 4096
        and gt_class_to_avoid.ndim <= 5
    ):
        return reference.cross_focal(
            preds,
            targets,
            weight_pos,
            gamma,
            alpha,
            num_classes,
            gt_class_to_avoid,
            reduction,
        )
    if preds.shape[-1] != num_classes:
        raise ValueError("Incorrect cross-focal class count")
    return _Focal.apply(preds, targets, weight_pos, gamma, alpha, gt_class_to_avoid)
