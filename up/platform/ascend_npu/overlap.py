"""Pairwise UP box overlaps for Ascend."""

import torch


@torch.no_grad()
def overlap(b1, b2, mode="IoU"):
    """Use direct width × height products instead of reducing pairs on Ascend."""
    if mode not in ("IoU", "IoF", "IoS"):
        raise ValueError("overlap mode must be IoU, IoF or IoS")
    if b1.numel() == 0 or b2.numel() == 0:
        return b1.new_zeros((0,))

    x1, y1, x2, y2 = b1[:, None, :4].unbind(-1)
    u1, v1, u2, v2 = b2[None, :, :4].unbind(-1)
    width = (torch.minimum(x2, u2) - torch.maximum(x1, u1) + 1).clamp(min=0)
    height = (torch.minimum(y2, v2) - torch.maximum(y1, v1) + 1).clamp(min=0)
    intersection = width * height
    area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
    area2 = (u2 - u1 + 1) * (v2 - v1 + 1)
    denominator = (
        area1 + area2 - intersection
        if mode == "IoU"
        else area1
        if mode == "IoF"
        else area2
    )
    return intersection / denominator.clamp(min=1)
