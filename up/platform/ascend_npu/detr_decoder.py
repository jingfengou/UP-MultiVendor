"""Training-only attention for the post-norm DETR decoder on Ascend 910B2C."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.detr.official.transformer import TransformerDecoderLayer


def _supported(layer):
    return (
        type(layer) is nn.MultiheadAttention
        and layer.training
        and getattr(getattr(layer.forward, "func", layer.forward), "__func__", None)
        is nn.MultiheadAttention.forward
        and layer.embed_dim == layer.kdim == layer.vdim == 256
        and layer.num_heads == 8
        and layer.in_proj_weight is not None
        and layer.in_proj_bias is not None
        and layer.bias_k is None
        and layer.bias_v is None
        and not layer.add_zero_attn
        and not layer.batch_first
        and layer.dropout in (0.0, 0.1)
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer._backward_hooks
        and not layer._backward_pre_hooks
    )


def _context(layer, query, key, value, padding=None):
    import torch_npu

    # Keep the three distinct projections, pre-matmul scale and RNG order.
    # The decoder discards the attention scores for both of its branches.
    q, k, v = [
        F.linear(x, w, b)
        for x, w, b in zip(
            (query, key, value),
            layer.in_proj_weight.chunk(3),
            layer.in_proj_bias.chunk(3),
            strict=True,
        )
    ]
    if padding is not None:
        padding = (
            padding[:, None, None, :]
            .expand(query.size(1), 1, query.size(0), key.size(0))
            .contiguous()
        )
    result = torch_npu.npu_fusion_attention(
        q * math.sqrt(1.0 / layer.head_dim),
        k,
        v,
        layer.num_heads,
        "SBH",
        atten_mask=padding,
        scale=1.0,
        keep_prob=1.0 - layer.dropout,
    )[0]
    return F.linear(result, layer.out_proj.weight, layer.out_proj.bias)


def _post(
    block,
    tgt,
    memory,
    tgt_mask=None,
    memory_mask=None,
    tgt_key_padding_mask=None,
    memory_key_padding_mask=None,
    pos=None,
    query_pos=None,
):
    mask = memory_key_padding_mask
    if (
        not block.training
        or tgt_mask is not None
        or memory_mask is not None
        or tgt_key_padding_mask is not None
        or mask is None
        or mask.dtype != torch.bool
        or mask.device != tgt.device
        or tgt.device.type != "npu"
        or tgt.dtype != torch.float32
        or tgt.ndim != 3
        or tgt.size(0) != 100
        or tgt.size(2) != 256
        or not 0 < tgt.size(1) <= 8
        or memory.ndim != 3
        or memory.shape[1:] != tgt.shape[1:]
        or not 512 <= memory.size(0) <= 2048
        or mask.shape != (tgt.size(1), memory.size(0))
        or pos is None
        or pos.shape != memory.shape
        or query_pos is None
        or query_pos.shape != tgt.shape
        or any(
            x.dtype != tgt.dtype or x.device != tgt.device
            for x in (memory, pos, query_pos)
        )
        or torch.is_autocast_enabled("npu")
        or torch.npu.matmul.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
        or torch.jit.is_tracing()
        or not _supported(block.self_attn)
        or not _supported(block.multihead_attn)
    ):
        return TransformerDecoderLayer.forward_post(
            block,
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            mask,
            pos,
            query_pos,
        )

    query = block.with_pos_embed(tgt, query_pos)
    context = _context(block.self_attn, query, query, tgt)
    tgt = block.norm1(tgt + block.dropout1(context))
    context = _context(
        block.multihead_attn,
        block.with_pos_embed(tgt, query_pos),
        block.with_pos_embed(memory, pos),
        memory,
        mask,
    )
    tgt = block.norm2(tgt + block.dropout2(context))
    branch = block.linear2(block.dropout(block.activation(block.linear1(tgt))))
    return block.norm3(tgt + block.dropout3(branch))


def optimize_decoder(decoder):
    import torch_npu

    if not (
        hasattr(torch_npu, "npu_fusion_attention")
        and torch_npu.__version__.split("+")[0].startswith("2.7.1")
    ):
        return
    for layer in decoder.layers:
        if (
            type(layer) is TransformerDecoderLayer
            and not layer.normalize_before
            and getattr(layer.forward_post, "__func__", None)
            is TransformerDecoderLayer.forward_post
        ):
            layer.forward_post = partial(_post, layer)
