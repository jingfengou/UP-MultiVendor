"""Optional fundamentalvision/Deformable-DETR CUDA extension (Apache-2.0)."""

import torch
from torch.autograd.function import once_differentiable

try:
    import MultiScaleDeformableAttention as _op
except ModuleNotFoundError as error:
    if error.name != "MultiScaleDeformableAttention":
        raise
    _op = None


class _FusedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, shapes, starts, locations, weights):
        ctx.save_for_backward(value, shapes, starts, locations, weights)
        ctx.step = min(64, value.size(0))
        return _op.ms_deform_attn_forward(
            value, shapes, starts, locations, weights, ctx.step
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dv, dl, dw = _op.ms_deform_attn_backward(
            *ctx.saved_tensors, grad.contiguous(), ctx.step
        )
        return dv, None, None, dl, dw


def fused_attention(value, shapes, starts, locations, weights):
    if (
        _op is None
        or not value.is_cuda
        or value.dtype not in (torch.float32, torch.float64)
    ):
        return None
    if not value.size(0) or (value.size(0) > 64 and value.size(0) % 64):
        return None
    if shapes.dtype != torch.long or starts.dtype != torch.long:
        return None
    if value.dtype != locations.dtype or value.dtype != weights.dtype:
        return None
    args = (value, shapes, starts, locations, weights)
    if any(t.device != value.device for t in args):
        return None
    return _FusedAttention.apply(*(t.contiguous() for t in args))
