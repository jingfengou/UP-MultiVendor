"""Aligned C500 RPN proposal packing for inference only."""

import torch
from torch.nn import functional as F

from up.tasks.det.models.utils.bbox_helper import offset2bbox


def aligned_proposals(anchors, offsets, scores, bounds, k):
    """Compact clipped anchors before selection, preserving the original tie order."""
    batch = bounds.size(0)
    lengths = [len(a) for a in anchors]
    all_anchors = torch.cat(anchors).expand(batch, -1, -1)
    deltas = torch.cat(offsets, 1)
    decoded = offset2bbox(all_anchors.reshape(-1, 4), deltas.reshape(-1, 4))
    boxes = torch.minimum(
        decoded.view(batch, -1, 4).clamp_min_(0), bounds.repeat(1, 1, 2)
    )
    confidence = torch.cat(scores, 1).reshape(-1)
    valid = (boxes[:, :, 2:] > boxes[:, :, :2]).all(2)
    sizes = torch.stack([part.sum(1) for part in valid.split(lengths, 1)], dim=1)
    finite = confidence.isfinite().all().view(1)
    *counts, ok = torch.cat((sizes.flatten(), finite.long())).tolist()
    if not ok or not min(counts):
        # Leave empty-level sentinels and exceptional scores to the UP path.
        return None

    flat_ids = None
    if sum(counts) != confidence.numel():
        flat_ids = torch.nonzero(valid.flatten()).flatten()
        compact = confidence.index_select(0, flat_ids)
    else:
        compact = confidence

    # Top-k breaks ties based on the actual length of each score vector. Only
    # pad the selected indices, never the input; zero boxes are ignored by NMS.
    offset = 0
    picks = []
    for group in compact.split(counts):
        n = min(k, len(group))
        ids = group.topk(n, sorted=True).indices + offset
        if n < k:
            ids = F.pad(ids, (0, k - n), value=-1)
        picks.append(ids)
        offset += len(group)

    selected = torch.stack(picks)
    ids = selected.clamp_min(0)
    if flat_ids is not None:
        ids = flat_ids[ids]
    result = torch.cat((boxes.view(-1, 4)[ids], confidence[ids].unsqueeze(-1)), dim=2)
    result.masked_fill_((selected < 0).unsqueeze(-1), 0)
    # The shared grouped NMS expects level-major, then image-major rows.
    return result.view(batch, len(anchors), k, 5).transpose(0, 1).reshape(-1, k, 5)
