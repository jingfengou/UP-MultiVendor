"""Opt-in bindings for UP's compiled MLU590 extension."""

from importlib import import_module
from os import getenv

from torch.autograd import Function
from torch.autograd.function import once_differentiable

from up.platform import torch_native


_MODES = {"IoU": 0, "IoF": 1, "IoS": 2}


def _enabled(operation):
    selection = getenv("UP_MLU_CPP_OPS", "")
    return selection == "1" or operation in selection.split(",")


def _extension():
    try:
        return import_module("._mlu_native", __package__)
    except ImportError as error:
        raise RuntimeError(
            "Build the Cambricon extension with "
            "python up/platform/cambricon_mlu/setup_native.py build_ext --inplace"
        ) from error


def overlap(b1, b2, mode="IoU"):
    """Use BANG C for pairwise box overlap when explicitly enabled."""
    if not _enabled("overlap"):
        return torch_native.overlap(b1, b2, mode)
    if mode not in _MODES:
        raise ValueError("overlap mode must be IoU, IoF or IoS")
    return _extension().overlap(b1, b2, _MODES[mode])


def naive_nms(dets, thresh, *, offset):
    """Use the BANG C offset-coordinate kernel when explicitly enabled."""
    if not _enabled("naive_nms"):
        return torch_native.naive_nms(dets, thresh, offset=offset)
    return _extension().naive_nms(dets, thresh, offset)


class _SigmoidFocal(Function):
    @staticmethod
    def forward(ctx, preds, targets, weight_pos, gamma, alpha, reduce):
        ctx.save_for_backward(preds, targets, weight_pos)
        ctx.parameters = gamma, alpha, reduce
        return _extension().focal(preds, targets, weight_pos, gamma, alpha, reduce, None)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grad = _extension().focal(*ctx.saved_tensors, *ctx.parameters, grad_output)
        return grad, None, None, None, None, None


def sigmoid_focal(preds, targets, weight_pos, gamma, alpha, num_classes, reduction):
    """Use the compiled loss and first-order gradient when explicitly enabled."""
    if not _enabled("sigmoid_focal"):
        return torch_native.sigmoid_focal(
            preds, targets, weight_pos, gamma, alpha, num_classes, reduction
        )
    if preds.ndim != 2 or preds.shape[-1] != num_classes or reduction not in ("none", "sum", "mean"):
        raise ValueError("Invalid focal input, class count or reduction")
    return _SigmoidFocal.apply(preds, targets, weight_pos, gamma, alpha, reduction != "none")
