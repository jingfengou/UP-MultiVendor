"""Preserve DETR's FP32 attention while avoiding general mask broadcasts."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import _fusion


class _PaddedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kt, mask, heads):
        ctx.save_for_backward(q, kt)
        bias = _fusion.attention_bias(mask, heads, q.size(1))
        # The output aliases only the new bias. Keeping beta=1 preserves the
        # exact baddbmm path for valid columns and for fully masked rows.
        return torch.baddbmm(bias, q, kt, out=bias)

    @staticmethod
    def backward(ctx, grad):
        q, kt = ctx.saved_tensors
        dq = torch.bmm(grad, kt.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        dkt = torch.bmm(q.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return dq, dkt, None, None


class PaddedSelfAttention(nn.MultiheadAttention):
    """Specialize only the sequence-first, masked FP32 DETR encoder."""

    def __init__(self, source):
        # No random initialization on a real device. Keep the original
        # parameters, optimizer references, buffer names and state_dict keys.
        super().__init__(
            source.embed_dim, source.num_heads, dropout=source.dropout, device="meta"
        )
        self.in_proj_weight = source.in_proj_weight
        self.in_proj_bias = source.in_proj_bias
        self.out_proj = source.out_proj
        self.training = source.training

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        mask = key_padding_mask
        if (
            query is not key
            or key is value
            or not query.is_cuda
            or query.dtype != torch.float32
            or query.ndim != 3
            or value.shape != key.shape
            or mask is None
            or mask.dtype != torch.bool
            or mask.device != query.device
            or mask.shape != (query.size(1), query.size(0))
            or not mask.is_contiguous()
            or not (0 < query.size(0) <= 65535 and 0 < query.size(1) <= 65535)
            or query.size(0) ** 2 * query.size(1) * self.num_heads >= 2**31
            or not need_weights
            or average_attn_weights
            or attn_mask is not None
            or is_causal
            or torch.is_autocast_enabled()
            or torch.jit.is_tracing()
        ):
            return super().forward(
                query,
                key,
                value,
                key_padding_mask,
                need_weights,
                attn_mask,
                average_attn_weights,
                is_causal,
            )
        length, batch, width = query.shape
        heads, dim = self.num_heads, self.head_dim
        # key != value selects three separate projections in the original MHA.
        q, k, v = [
            F.linear(x, w, b).view(length, batch * heads, dim).transpose(0, 1)
            for x, w, b in zip(
                (query, key, value),
                self.in_proj_weight.chunk(3),
                self.in_proj_bias.chunk(3),
                strict=True,
            )
        ]
        scores = _PaddedProduct.apply(
            q * math.sqrt(1.0 / dim), k.transpose(1, 2), mask, heads
        )
        weights = F.softmax(scores, dim=-1)
        if self.training and self.dropout:
            weights = F.dropout(weights, p=self.dropout)
        context = torch.bmm(weights, v).transpose(0, 1).contiguous()
        output = F.linear(
            context.view(length * batch, width),
            self.out_proj.weight,
            self.out_proj.bias,
        )
        return output.view(length, batch, width), weights.view(
            batch, heads, length, length
        )


def optimize_padding(transformer):
    for layer in transformer.encoder.layers:
        m = layer.self_attn
        if (
            type(m) is nn.MultiheadAttention
            and m.embed_dim == m.kdim == m.vdim == 256
            and m.num_heads == 8
            and m.in_proj_weight is not None
            and m.in_proj_bias is not None
            and m.bias_k is None
            and m.bias_v is None
            and not m.add_zero_attn
            and not m.batch_first
            and not m._forward_hooks
            and not m._forward_pre_hooks
        ):
            layer.self_attn = PaddedSelfAttention(m)
