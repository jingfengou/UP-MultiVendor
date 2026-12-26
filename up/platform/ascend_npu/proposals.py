"""Batched FP32 PAP proposals for continuous (aligned) coordinates."""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def rpn_proposals_aligned(anchors, offsets, scores, bounds, k):
    """Decode, clip, and filter before top-k, independently per image and level."""
    levels = []
    finite = []
    for base, delta, score in zip(anchors, offsets, scores, strict=True):
        size = base[:, 2:] - base[:, :2]
        center = base[:, :2] + 0.5 * size
        predicted = delta[..., :2] * size + center
        extent = delta[..., 2:].clamp(max=math.log(1000.0 / 16.0)).exp() * size
        left = torch.minimum((predicted - 0.5 * extent).clamp_min(0), bounds)
        right = torch.minimum((predicted + 0.5 * extent).clamp_min(0), bounds)
        valid = (right > left).all(-1)
        confidence = score.squeeze(-1)
        finite.append(confidence.isfinite().all())
        count = min(len(base), k)
        values, indices = confidence.masked_fill(~valid, -torch.inf).topk(
            count, sorted=True
        )
        xy = indices[..., None].expand(-1, -1, 2)
        boxes = torch.cat(
            (left.gather(1, xy), right.gather(1, xy), values[..., None]), -1
        )
        # The caller masks zero-area padding before suppression.
        boxes.masked_fill_(values.isneginf()[..., None], 0)
        levels.append(F.pad(boxes, (0, 0, 0, k - count)))
    if not torch.stack(finite).all():
        return None
    return torch.cat(levels)
