"""Device-side helpers for fixed-geometry anchors and maximum-IoU matching."""

import torch


def cached_geometry(generator, build, sizes, device, pad_shape=None):
    """Keep only the most recent grid and flag set per immutable generator."""
    device = torch.device(device)
    if device.type == "npu" and device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    kind = "_up_anchor_grid" if pad_shape is None else "_up_anchor_flags"
    key = (
        tuple(map(tuple, sizes)),
        device,
        generator.base_anchors[0].dtype,
        None if pad_shape is None else tuple(pad_shape[:2]),
    )
    entry = getattr(generator, kind, None)
    if entry is None or entry[0] != key:
        args = (sizes,) if pad_shape is None else (sizes, pad_shape)
        entry = key, build(generator, *args, device=device)
        setattr(generator, kind, entry)
    return entry[1]


def match_iou(overlaps, positive, negative, low_quality_min=None, labels=None):
    """Match non-empty [GT, boxes] overlaps with all maximum ties retained."""
    best, owner = overlaps.max(dim=0)
    lower, upper = negative if isinstance(negative, tuple) else (0.0, negative)
    background = (best >= lower) & (best < upper)
    ids = torch.where(best >= positive, owner + 1, background.long() - 1)
    if low_quality_min is not None:
        maxima = overlaps.max(dim=1, keepdim=True).values
        tied = (overlaps == maxima) & (maxima >= low_quality_min)
        # The sequential assigner overwrites ties with the last eligible GT.
        gt = torch.arange(
            1, len(overlaps) + 1, device=overlaps.device, dtype=torch.int32
        )
        last = (tied.int() * gt[:, None]).amax(dim=0)
        ids = torch.where(last > 0, last.long(), ids)
    classes = None
    if labels is not None:
        classes = labels.index_select(0, (ids - 1).clamp_min(0))
        classes = torch.where(ids > 0, classes.long(), -1)
    return ids, best, classes
