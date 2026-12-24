"""CNNL inference-statistics BatchNorm with a trainable affine transform."""

import torch

from up.utils.model.bn_helper import FrozenBatchNorm2d

from . import _bn


class _FrozenBNReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps, residual):
        x = x.contiguous(memory_format=torch.channels_last)
        if residual is not None:
            residual = residual.contiguous(memory_format=torch.channels_last)
        out = _bn.forward(x, weight, bias, mean, var, eps, residual)
        ctx.save_for_backward(x, out, weight, bias, mean, var)
        ctx.eps = eps
        ctx.residual = residual is not None
        return out

    @staticmethod
    def backward(ctx, grad):
        x, out, weight, bias, mean, var = ctx.saved_tensors
        dx, dw, db, dr = _bn.backward(
            x,
            out,
            grad.contiguous(memory_format=torch.channels_last),
            weight,
            bias,
            mean,
            var,
            ctx.eps,
            ctx.residual,
        )
        return dx, dw, db, None, None, None, dr if ctx.residual else None


def _activate(x, norm, residual=None):
    return _FrozenBNReLU.apply(
        x,
        norm.weight,
        norm.bias,
        norm.running_mean,
        norm.running_var,
        norm.eps,
        residual,
    )


def frozen_bottleneck(block, x):
    """Only fuse frozen affine norms in FP32 channels-last ResNet blocks."""
    if (
        x.dtype != torch.float32
        or block.drop_path is not None
        or not x.is_contiguous(memory_format=torch.channels_last)
        or torch.is_autocast_enabled("mlu")
        or not all(
            type(norm) is FrozenBatchNorm2d
            and not norm.training
            and norm.affine
            and norm.track_running_stats
            and norm.weight.dtype == x.dtype
            and not norm._forward_hooks
            and not norm._forward_pre_hooks
            for norm in (block.norm1, block.norm2, block.norm3)
        )
    ):
        return None
    y = _activate(block.conv1(x), block.norm1)
    y = _activate(block.conv2(y), block.norm2)
    y = block.conv3(y)
    residual = block.downsample(x) if block.downsample is not None else x
    return _activate(y, block.norm3, residual)
