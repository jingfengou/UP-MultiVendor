"""Continuous-coordinate, score-ordered NMS using bounded device tensors."""

import torch


def _overlaps(left, right, threshold):
    x1, y1, x2, y2 = left.unbind(1)
    u1, v1, u2, v2 = right.unbind(1)
    w = (torch.minimum(x2[:, None], u2) - torch.maximum(x1[:, None], u1)).clamp_min_(0)
    h = (torch.minimum(y2[:, None], v2) - torch.maximum(y1[:, None], v1)).clamp_min_(0)
    intersection = w.mul_(h)
    area = (x2 - x1) * (y2 - y1)
    other = (u2 - u1) * (v2 - v1)
    union = (area[:, None] + other).sub_(intersection)
    return intersection.div_(union) > threshold


@torch.no_grad()
def block_nms(boxes, scores, threshold, *, limit=None, block_size=2048, stable=True):
    """Return the greedy NMS indices, optionally stopping at an exact top-K."""
    if boxes.dtype != torch.float32 or scores.dtype != torch.float32:
        raise TypeError("block_nms requires FP32 boxes and scores")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    # PAP follows TorchVision CPU tie order; UP uses its device argsort.
    order = scores.argsort(descending=True, stable=stable)
    kept = []
    count = 0
    for ids in order.split(block_size):
        if not len(ids):
            break
        current = boxes.index_select(0, ids)
        eligible = torch.ones_like(ids, dtype=torch.bool)
        for previous in kept:
            if len(previous):
                earlier = boxes.index_select(0, previous)
                eligible &= ~_overlaps(earlier, current, threshold).any(dim=0)

        # Strictly upper triangular: each round fixes at least one more decision.
        # Always mask the original edges so suppressed boxes cannot suppress others.
        positions = torch.arange(len(ids), device=ids.device, dtype=torch.int32)
        edges = _overlaps(current, current, threshold) & (
            positions[:, None] < positions
        )
        active = eligible
        for _ in range(len(ids)):
            updated = eligible & ~(edges & active[:, None]).any(dim=0)
            if torch.equal(updated, active):
                break
            active = updated
        chosen = ids[active]
        kept.append(chosen)
        count += len(chosen)
        if limit is not None and count >= limit:
            break
    return torch.cat(kept)[:limit] if kept else order
