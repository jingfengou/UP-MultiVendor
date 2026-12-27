"""HF32 bottleneck convolutions for DETR training on 910B2C."""

import torch

from . import packed_conv, subsample
from .projection_gradient import build_gradient as build_gradient
from .projection_gradient import weight_gradient


def _downsample_dx(grad, transposed, h, w):
    """Apply the adjoint of the stride-two grid, then the HF32 filter."""
    n, groups, _, _, lanes = grad.shape
    channels = groups * lanes
    dense = grad.new_empty((n, groups, h, w, lanes))
    subsample._launch(grad, dense, h, w, True, subsample._packed_kernel)
    return packed_conv._conv(
        dense, transposed, None, (channels, channels, 3, 1, 1), hf32=True
    )


class Projection(torch.autograd.Function):
    """C8 projections and spatial convolutions with the original gradient precision."""

    @staticmethod
    def forward(ctx, x, weight, filters=None, stride=1):
        o, c, k, r = weight.shape
        if (
            stride not in (1, 2)
            or (stride == 2 and (k != 3 or c not in (128, 512)))
            or k not in (1, 3)
            or r != k
            or (k == 3 and (c != o or c > 512))
            or c not in (64, 128, 256, 512, 1024, 2048)
            or o not in (64, 128, 256, 512, 1024, 2048)
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or not x.is_contiguous()
            or weight.device != x.device
        ):
            raise ValueError("Expected a contiguous FP32 bottleneck filter")
        transposed = None
        if filters is not None:
            blocked, transposed = filters[weight]
            stream = torch.npu.current_stream(weight.device)
            blocked.record_stream(stream)
            if transposed is not None:
                transposed.record_stream(stream)
        else:
            blocked = packed_conv.training_filter(weight)
        ctx.stride = stride
        ctx.save_for_backward(x, weight, blocked, transposed)
        return packed_conv._conv(x, blocked, None, (c, o, k, stride, k // 2), hf32=True)

    @staticmethod
    def backward(ctx, grad):
        x, weight, blocked, transposed = ctx.saved_tensors
        batch, _, h, w, _ = x.shape
        o, c, k, _ = weight.shape
        dx = dw = None
        with torch.npu.device(x.device):
            grad = grad.contiguous()
            if ctx.stride == 2 and (
                transposed is None
                or max(h, w) > 512
                or not subsample._plain_grid(grad)
                or subsample._packed_kernel() is None
            ):
                # Fall back to CANN when the grid kernel is unavailable.
                dx, dw, _ = torch.ops.aten.convolution_backward.default(
                    packed_conv.unpack(grad),
                    packed_conv.unpack(x),
                    weight,
                    None,
                    [2, 2],
                    [1, 1],
                    [1, 1],
                    False,
                    [0, 0],
                    1,
                    [ctx.needs_input_grad[0], ctx.needs_input_grad[1], False],
                )
                return (
                    packed_conv.pack(dx) if ctx.needs_input_grad[0] else None,
                    dw,
                    None,
                    None,
                )
            if ctx.needs_input_grad[0]:
                if transposed is None:
                    transposed = packed_conv.training_filter(weight, transpose=True)
                if ctx.stride == 2:
                    dx = _downsample_dx(grad, transposed, h, w)
                else:
                    dx = packed_conv._conv(
                        grad, transposed, None, (o, c, k, 1, k // 2), hf32=True
                    )
            if ctx.needs_input_grad[1]:
                if k == 1 and h * w <= 65535:
                    dw = weight_gradient(x, grad).view_as(weight)
                else:
                    # The pointwise DMA stride is a 16-bit count of 32-byte blocks.
                    buf = torch.empty_like(blocked)
                    packed_conv._launch(
                        x,
                        blocked,
                        None,
                        grad,
                        (batch, c, h, w, o, k, ctx.stride, k // 2),
                        dw=buf,
                    )
                    dw = packed_conv.restore_filter(buf, weight)
        return (dx, dw, None, None)[: len(ctx.needs_input_grad)]
