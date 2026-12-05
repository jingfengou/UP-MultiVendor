"""Dispatch verified MLU590 kernels, with Torch as the portable fallback."""

from functools import lru_cache
from importlib import import_module
from os import getenv

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from up.platform import torch_native

_MODES = {"IoU": 0, "IoF": 1, "IoS": 2}
_VERIFIED = frozenset(
    {
        "overlap",
        "naive_nms",
        "sigmoid_focal",
        "psroi_align",
        "softmax_focal",
        "bev_iou",
        "iou3d",
        "nms3d",
        "psroi_pool",
        "cross_focal",
        "nms3d_normal",
        "points_in_boxes",
        "roiaware",
        "roipoint",
    }
)


def _enabled(operation):
    selection = getenv("UP_MLU_CPP_OPS", "1")
    return (
        operation in _VERIFIED
        and (selection == "1" or operation in selection.split(","))
        and _installed_extension() is not None
    )


def _mlu_fp32(first, *rest):
    return (
        first.device.type == "mlu"
        and first.dtype == torch.float32
        and all(
            item.device == first.device and item.dtype == first.dtype for item in rest
        )
    )


def _focal_inputs(preds, targets, weight):
    return (
        _mlu_fp32(preds)
        and targets.device == preds.device
        and targets.dtype in (torch.int32, torch.int64)
        and targets.shape == preds.shape[:1]
        and preds.ndim == 2
        and preds.shape[1] > 0
        and weight.numel() == 1
        and weight.dtype == torch.float32
        and (weight.device == preds.device or weight.device.type == "cpu")
    )


@lru_cache(maxsize=1)
def _installed_extension():
    try:
        return import_module("._mlu_native", __package__)
    except (ImportError, OSError):
        return None


def _extension():
    module = _installed_extension()
    if module is None:
        raise RuntimeError(
            "Build the Cambricon extension with "
            "UP_BUILD_PLATFORM=cambricon_mlu python setup.py build_ext --inplace"
        )
    return module


def overlap(b1, b2, mode="IoU"):
    """Use BANG C for FP32 pairwise box overlap."""
    if not _enabled("overlap") or not _mlu_fp32(b1, b2):
        return torch_native.overlap(b1, b2, mode)
    if mode not in _MODES:
        raise ValueError("overlap mode must be IoU, IoF or IoS")
    return _extension().overlap(b1, b2, _MODES[mode])


def naive_nms(dets, thresh, *, offset):
    """Suppress presorted boxes using the requested coordinate offset."""
    if (
        not _enabled("naive_nms")
        or dets.device.type != "mlu"
        or len(dets) > 32768
        or dets.dtype != torch.float32
    ):
        return torch_native.naive_nms(dets, thresh, offset=offset)
    return _extension().naive_nms(dets, thresh, offset)


class _SigmoidFocal(Function):
    @staticmethod
    def forward(ctx, preds, targets, weight_pos, gamma, alpha, reduce):
        ctx.save_for_backward(preds, targets, weight_pos)
        ctx.parameters = gamma, alpha, reduce
        return _extension().focal(
            preds, targets, weight_pos, gamma, alpha, reduce, None
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grad = _extension().focal(*ctx.saved_tensors, *ctx.parameters, grad_output)
        return grad, None, None, None, None, None


def sigmoid_focal(preds, targets, weight_pos, gamma, alpha, num_classes, reduction):
    """Use the compiled loss and first-order gradient for supported inputs."""
    if not _enabled("sigmoid_focal") or not _focal_inputs(preds, targets, weight_pos):
        return torch_native.sigmoid_focal(
            preds, targets, weight_pos, gamma, alpha, num_classes, reduction
        )
    if (
        preds.ndim != 2
        or preds.shape[-1] != num_classes
        or reduction not in ("none", "sum", "mean")
    ):
        raise ValueError("Invalid focal input, class count or reduction")
    return _SigmoidFocal.apply(
        preds, targets, weight_pos, gamma, alpha, reduction != "none"
    )
