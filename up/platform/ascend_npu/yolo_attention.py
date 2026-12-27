"""Keep YOLO26s attention weights in their original orientation on Ascend."""

from functools import partial

import torch

from up.tasks.det.plugins.yolo26.models.blocks import Attention

from .yolo_channels import _training


def _attend(m, x):
    if (
        not _training(m)
        or x.device.type != "npu"
        or x.dtype != torch.float16
        or x.shape != (32, 256, 20, 20)
        or (m.num_heads, m.head_dim, m.key_dim) != (4, 64, 32)
        or torch.get_autocast_dtype("npu") != torch.float16
    ):
        return Attention.forward(m, x)
    batch, channels, h, w = x.shape
    packed = m.qkv(x).view(batch, m.num_heads, -1, h * w)
    q, k, v = packed.split((m.key_dim, m.key_dim, m.head_dim), 2)
    scores = ((q.transpose(-2, -1) @ k) * m.scale).softmax(-1)
    # Move the transpose to the narrower value and result, not the 400 x 400 probabilities.
    output = (scores @ v.transpose(-2, -1)).transpose(-2, -1).contiguous()
    position = m.pe(v.reshape(batch, channels, h, w))
    return m.proj(output.view(batch, channels, h, w) + position)


def optimize_attention(net):
    for m in net.modules():
        if (
            type(m) is Attention
            and getattr(m.forward, "__func__", None) is Attention.forward
        ):
            m.forward = partial(_attend, m)
