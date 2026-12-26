"""Training-only MLU590 fast paths for the packaged DETR-R50 model."""

from math import sqrt

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import Bottleneck

from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.tasks.det.plugins.detr.official.box_ops import box_cxcywh_to_xyxy
from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher

from . import _detr


def _fp32(x):
    return (
        x.device.type == "mlu"
        and x.dtype == torch.float32
        and not torch.is_autocast_enabled("mlu")
        and not torch.jit.is_tracing()
    )


class _AffineReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bias, skip):
        out, _ = _detr.affine(x, scale, bias, skip, False)
        ctx.save_for_backward(scale, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        scale, out = ctx.saved_tensors
        fmt = (
            torch.channels_last
            if out.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        dx, ds = _detr.affine(
            grad.contiguous(memory_format=fmt),
            scale,
            None,
            out,
            ctx.needs_input_grad[3],
        )
        return dx, None, None, ds


def _activate(x, bn, skip=None):
    fmt = (
        torch.channels_last
        if x.is_contiguous(memory_format=torch.channels_last)
        else torch.contiguous_format
    )
    if (
        not _fp32(x)
        or x.size(1) not in (64, 128, 256, 512, 1024, 2048)
        or not x.is_contiguous(memory_format=fmt)
        or not 0 < x.numel() < 2**31 - 8193
        or (skip is not None and not skip.is_contiguous(memory_format=fmt))
        or bn._forward_hooks
        or bn._forward_pre_hooks
    ):
        return torch.relu(bn(x) if skip is None else bn(x) + skip)
    # These are buffers in DETR. Refresh after loading another checkpoint or moving devices.
    tensors = (bn.weight, bn.bias, bn.running_mean, bn.running_var)
    key = tuple((t.data_ptr(), t._version) for t in tensors)
    if getattr(bn, "_affine_key", None) != key:
        scale = bn.weight * (bn.running_var + 1e-5).rsqrt()
        bn._affine = (scale, bn.bias - bn.running_mean * scale)
        bn._affine_key = key
    return _AffineReLU.apply(x, *bn._affine, skip)


class _FrozenBlock(Bottleneck):
    def __init__(self, source):
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        self.downsample = source.downsample
        self.stride = source.stride
        self.training = source.training

    def forward(self, x):
        if not self.training or not _fp32(x):
            return super().forward(x)
        y = _activate(self.conv1(x), self.bn1)
        y = _activate(self.conv2(y), self.bn2)
        y = self.conv3(y)
        skip = x if self.downsample is None else self.downsample(x)
        return _activate(y, self.bn3, skip)


class _MaskedAttention(nn.MultiheadAttention):
    """Use a per-head row of padding bias, keeping PyTorch's attention and dropout."""

    def __init__(self, source):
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
            not self.training
            or not _fp32(query)
            or query.ndim != 3
            or not need_weights
            or attn_mask is not None
            or is_causal
            or mask is None
            or mask.dtype != torch.bool
            or mask.device != query.device
            or mask.shape != (query.size(1), key.size(0))
            or not 0 < mask.numel() < (2**31 - 2049) // self.num_heads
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
        t, batch, channels = query.shape
        s = key.size(0)
        n = batch * self.num_heads
        bias = _detr.pad_rows(mask.contiguous(), self.num_heads)
        q, k, v = F._in_projection_packed(
            query, key, value, self.in_proj_weight, self.in_proj_bias
        )
        q = q.view(t, n, self.head_dim).transpose(0, 1)
        k = k.view(s, n, self.head_dim).transpose(0, 1)
        v = v.view(s, n, self.head_dim).transpose(0, 1)
        scores = torch.baddbmm(bias, q * sqrt(1.0 / self.head_dim), k.transpose(1, 2))
        weights = F.dropout(F.softmax(scores, dim=-1), self.dropout, training=True)
        y = torch.bmm(weights, v).transpose(0, 1).contiguous().view(t * batch, channels)
        y = F.linear(y, self.out_proj.weight, self.out_proj.bias)
        weights = weights.view(batch, self.num_heads, t, s)
        return y.view(t, batch, channels), weights.mean(
            1
        ) if average_attn_weights else weights


class _DecoderMatcher(HungarianMatcher):
    """Batch independent matching costs and transfer them to SciPy together."""

    @torch.no_grad()
    def match_layers(self, outputs, targets):
        logits = outputs["pred_logits"]
        sizes = [len(t["boxes"]) for t in targets]
        if (
            not _fp32(logits)
            or not outputs.get("aux_outputs")
            or not 0 < sum(sizes) <= 2048
            or any(
                t["labels"].dtype != torch.long or t["boxes"].dtype != torch.float32
                for t in targets
            )
        ):
            return None
        layers = [outputs, *outputs["aux_outputs"]]
        queries = logits.size(1)
        truth = torch.cat([t["boxes"] for t in targets])
        labels = torch.cat([t["labels"] for t in targets])
        # A target can match queries of its own image only.
        owner = torch.tensor(
            [i for i, n in enumerate(sizes) for _ in range(n)], device=logits.device
        )
        prob = (
            torch.stack([p["pred_logits"] for p in layers], 1).flatten(1, 2).softmax(-1)
        )
        classification = -prob[owner, :, labels]
        boxes = torch.stack([p["pred_boxes"] for p in layers], 1).flatten(1, 2)
        pred = boxes.index_select(0, owner)
        distance = torch.cdist(pred, truth[:, None], p=1).squeeze(-1)
        a, b = box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(truth)[:, None]
        lo, hi = a[..., :2], a[..., 2:]
        left, right = b[..., :2], b[..., 2:]

        def area(wh):
            return wh[..., 0] * wh[..., 1]

        inter = area((torch.minimum(hi, right) - torch.maximum(lo, left)).clamp_min(0))
        union = area(hi - lo) + area(right - left) - inter
        cover = area((torch.maximum(hi, right) - torch.minimum(lo, left)).clamp_min(0))
        giou = inter / union - (cover - union) / cover
        cost = (
            self.cost_bbox * distance
            + self.cost_class * classification
            - self.cost_giou * giou
        )
        blocks = cost.cpu().numpy().T.reshape(len(layers), queries, -1)
        if not np.isfinite(blocks).all():
            return None
        ends = np.cumsum([0, *sizes])
        return [
            [
                tuple(
                    torch.from_numpy(i)
                    for i in linear_sum_assignment(block[:, start:end])
                )
                for start, end in zip(ends[:-1], ends[1:], strict=True)
            ]
            for block in blocks
        ]


def optimize_detr_training(model):
    for module in model.modules():
        if not isinstance(module, OfficialDetr):
            continue
        matcher = module.criterion.matcher
        if type(matcher) is HungarianMatcher:
            module.criterion.matcher = _DecoderMatcher(
                matcher.cost_class, matcher.cost_bbox, matcher.cost_giou
            ).train(matcher.training)
        body = module.detector.backbone[0].body
        for stage in (body.layer1, body.layer2, body.layer3, body.layer4):
            for i, block in enumerate(stage):
                if type(block) is Bottleneck and all(
                    type(bn) is FrozenBatchNorm2d
                    for bn in (block.bn1, block.bn2, block.bn3)
                ):
                    stage[i] = _FrozenBlock(block)
        transformer = module.detector.transformer
        for layer in (*transformer.encoder.layers, *transformer.decoder.layers):
            name = "multihead_attn" if hasattr(layer, "multihead_attn") else "self_attn"
            attn = getattr(layer, name)
            if (
                type(attn) is nn.MultiheadAttention
                and not attn.batch_first
                and attn._qkv_same_embed_dim
                and not attn.add_zero_attn
                and attn.bias_k is None
                and attn.bias_v is None
            ):
                setattr(layer, name, _MaskedAttention(attn))
