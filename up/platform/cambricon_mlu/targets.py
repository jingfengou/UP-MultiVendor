"""Batched MaxIoU assignment for UP's aligned FP32 detectors on MLU."""

import torch
from torch.nn.utils.rnn import pad_sequence

from up.platform import torch_native
from up.tasks.det.models.utils.mmdet_matcher import MMDetMaxIoUMatcher
from up.utils.general.global_flag import ALIGNED_FLAG

from . import _rpn, _sampling


def _ground_truth(images):
    gt = pad_sequence(images, batch_first=True)
    if not gt.size(1):
        gt = gt.new_zeros((len(images), 1, 5))
    valid = (gt[..., 2:4] - gt[..., :2] + ALIGNED_FLAG.offset > 1).all(-1)
    # Keep the indices from filter_by_size, including holes inside an image.
    width = gt.size(1)
    keys = torch.arange(width, device=gt.device) + (~valid).long() * width
    order = keys.argsort(1)
    return gt.gather(1, order[..., None].expand_as(gt)), valid.gather(1, order)


def _match(boxes, gt, valid, regions, matcher):
    if type(matcher) is MMDetMaxIoUMatcher:
        scores = matcher.overlaps(boxes, gt)
        scores.masked_fill_(~valid.unsqueeze(-1), -1)
        return matcher.assign(scores)[0]
    matches = _rpn.batch_match(
        boxes,
        gt,
        valid,
        matcher.positive_iou_thresh,
        matcher.negative_iou_thresh,
        matcher.allow_low_quality_match,
        matcher.low_quality_thresh,
    )
    # Crowds are sparse. Use UP's original per-image IoF with no padded regions.
    if regions is not None:
        for image, ignore in enumerate(regions):
            if ignore is None or not ignore.numel():
                continue
            candidates = boxes[0 if len(boxes) == 1 else image]
            iof = torch_native.overlap(candidates, ignore, "IoF")
            ignored = iof.max(1).values > matcher.ignore_iou_thresh
            matches[image].masked_fill_(ignored & (matches[image] < 0), -2)
    return matches


def _supported(boxes, inputs):
    return (
        ALIGNED_FLAG.offset == 0
        and boxes.device.type == "mlu"
        and boxes.dtype == torch.float32
        and all(
            gt.dtype == boxes.dtype and gt.device == boxes.device
            for gt in inputs["gt_bboxes"]
        )
    )


def rpn_targets(anchors, inputs, matcher, sampler):
    limit = sampler.batch_size
    max_pos = int(limit * sampler.positive_percent)
    if not _supported(anchors, inputs) or not 0 < max_pos < limit:
        return None
    gt, valid = _ground_truth(inputs["gt_bboxes"])
    # Leave unusually large padded batches to UP's per-image memory checks.
    if (
        len(anchors) > 2_000_000
        or gt.size(0) * gt.size(1) * len(anchors) > 64 * 1024**2
    ):
        return None
    cache = inputs.get("_pap_targets")
    if cache is not None:
        cache["ground_truth"] = (gt, valid)
    matches = _match(anchors[None], gt, valid, inputs.get("gt_ignores"), matcher)
    pos, neg = matches >= 0, matches == -1
    counts = torch.stack((pos.sum(1), neg.sum(1)), 1).cpu().contiguous()
    order = _sampling.batch_prefix(counts, limit, max_pos)
    pairs = torch.cat((pos, neg), 1).nonzero().index_select(0, order.to(anchors.device))
    # Each row is an image's positive anchors followed by its negatives.
    image, column = pairs.unbind(1)
    positive = column < len(anchors)
    b, indices = pairs[positive].unbind(1)
    matched = matches[b, indices]
    cls = torch.full_like(matches, -1)
    labels = torch.zeros_like(column)
    loc = anchors.new_zeros((*matches.shape, 4))
    if len(indices):
        selected = gt[b, matched]
        if cache is not None:
            cache["rpn"] = (b, selected[:, :4])
        labels[positive] = selected[:, 4].long().clamp_max(1)
        loc[b, indices] = _rpn.encode_targets(anchors[indices], selected[:, :4], 0)
    cls[image, column % len(anchors)] = labels
    sizes = counts[:, 0].clamp_max(max_pos).tolist()
    sampled = torch.zeros_like(pos)
    sampled[image, column % len(anchors)] = True
    return (
        cls,
        loc,
        sampled,
        sampled & pos,
        list(indices.split(sizes)),
        list(matched.split(sizes)),
    )


def roi_targets(proposals, inputs, matcher, normalize, *, add_gt_as_proposals=True):
    batch = len(inputs["gt_bboxes"])
    if (
        not _supported(proposals, inputs)
        or not len(proposals)
        or len(proposals) % batch
    ):
        return None
    rows = proposals.reshape(batch, -1, proposals.size(1))
    expected = torch.arange(batch, device=rows.device, dtype=rows.dtype)[:, None]
    if not torch.equal(rows[..., 0], expected.expand_as(rows[..., 0])):
        return None
    cache = inputs.get("_pap_targets")
    if cache is not None and "ground_truth" in cache:
        gt, valid = cache["ground_truth"]
    else:
        gt, valid = _ground_truth(inputs["gt_bboxes"])
    count = rows.size(1) + (gt.size(1) if add_gt_as_proposals else 0)
    if gt.size(0) * gt.size(1) * count > 8 * 1024**2:
        return None
    boxes = rows[..., 1:5]
    if add_gt_as_proposals:
        boxes = torch.cat((boxes, gt[..., :4]), 1)
    bounds = []
    for info in inputs["image_info"]:
        h, w = info[:2]
        dw, dh = info[6:8] if len(info) > 6 else (0, 0)
        bounds.append([w + dw, h + dh] * 2)
    boxes = torch.minimum(boxes.clamp_min(0), boxes.new_tensor(bounds)[:, None])
    matches = _match(boxes, gt, valid, inputs.get("gt_ignores"), matcher)
    if add_gt_as_proposals:
        matches[:, rows.size(1) :].masked_fill_(~valid, -2)
    pos = matches >= 0
    sizes = pos.sum(1).tolist()
    pairs = torch.cat((pos, matches == -1), 1).nonzero()
    image, column = pairs.unbind(1)
    chosen = boxes[image, column % boxes.size(1)]
    rois = torch.cat((image.float()[:, None], chosen), 1)
    positive = (column < boxes.size(1)).nonzero().flatten()
    b, indices = pairs.index_select(0, positive).unbind(1)
    matched = matches[b, indices]
    pos_boxes = chosen.index_select(0, positive)
    selected = gt[b, matched]
    labels = image.new_zeros(len(image))
    targets = boxes.new_zeros((len(image), 4))
    weights = targets.clone()
    if cache is not None:
        cache["roi"] = (b, selected[:, :4])
    pos_labels = selected[:, 4].long()
    if len(indices):
        labels[positive] = pos_labels
        delta = _rpn.encode_targets(pos_boxes, selected[:, :4], 0)
        mean = delta.new_tensor(normalize["means"]).reshape(-1, 4)
        std = delta.new_tensor(normalize["stds"]).reshape(-1, 4)
        targets[positive] = (delta - mean) / std
        weights[positive] = 1
    record = list(
        zip(*(v.split(sizes) for v in (indices, matched, pos_boxes, pos_labels)))
    )
    return record, rois, labels, targets, weights


def positive_targets(gt_boxes, matched):
    # Gather positive GTs once instead of filtering again for every image.
    gt, _ = _ground_truth(gt_boxes)
    groups = [(i, ids) for i, ids in enumerate(matched) if ids is not None and len(ids)]
    images = [i for i, ids in groups for _ in range(len(ids))]
    rows = torch.tensor(images, device=gt.device, dtype=torch.long)
    columns = torch.cat([ids for _, ids in groups])
    return rows, gt[rows, columns, :4]
