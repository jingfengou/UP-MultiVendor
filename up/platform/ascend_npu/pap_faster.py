"""Ascend bindings for the standalone PAP detector, not UP's generic NMS."""

import os
from functools import partial

import torch
import torchvision

from .block_nms import block_nms
from .detection import cached_geometry, match_iou


def install_detection(mode):
    from mmdet.core.anchor.anchor_generator import AnchorGenerator
    from mmdet.core.bbox.assigners.max_iou_assigner import AssignResult, MaxIoUAssigner

    if mode not in ("base", "cache", "match", "both"):
        raise ValueError(f"Unknown PAP_910B_DETECTION mode: {mode}")
    # Training and validation alternate in the same interpreter.
    if not hasattr(AnchorGenerator, "_up_grid"):
        AnchorGenerator._up_grid = AnchorGenerator.grid_anchors
        AnchorGenerator._up_valid = AnchorGenerator.valid_flags
        MaxIoUAssigner._up_assign = MaxIoUAssigner.assign_wrt_overlaps

    def grid(self, featmap_sizes, device="npu"):
        return cached_geometry(self, AnchorGenerator._up_grid, featmap_sizes, device)

    def valid(self, featmap_sizes, pad_shape, device="npu"):
        return cached_geometry(
            self, AnchorGenerator._up_valid, featmap_sizes, device, pad_shape
        )

    def assign(self, overlaps, gt_labels=None):
        if (
            not overlaps.numel()
            or not self.gt_max_assign_all
            or not isinstance(self.neg_iou_thr, (float, tuple))
        ):
            return self._up_assign(overlaps, gt_labels)
        ids, best, classes = match_iou(
            overlaps,
            self.pos_iou_thr,
            self.neg_iou_thr,
            self.min_pos_iou if self.match_low_quality else None,
            gt_labels,
        )
        return AssignResult(len(overlaps), ids, best, labels=classes)

    cache = mode in ("cache", "both")
    AnchorGenerator.grid_anchors = grid if cache else AnchorGenerator._up_grid
    AnchorGenerator.valid_flags = valid if cache else AnchorGenerator._up_valid
    MaxIoUAssigner.assign_wrt_overlaps = (
        assign if mode in ("match", "both") else MaxIoUAssigner._up_assign
    )


def cpu_nms(dets, threshold):
    rows = dets.contiguous().cpu()
    return torchvision.ops.nms(rows[:, :4], rows[:, 4], threshold).to(dets.device)


def grouped_rpn_nms(boxes, scores, levels, nms_cfg):
    """NMS for clipped RPN boxes ordered by ascending FPN level."""
    if len(boxes) == 0:
        return torch.cat((boxes, scores[:, None]), dim=1), levels
    level_values = levels.to(boxes)
    offsets = level_values * (boxes.max() + 1)
    # Keep upstream's shifted coordinates and rounding, with one host copy.
    rows = torch.cat(
        (boxes + offsets[:, None], scores[:, None], level_values[:, None]), dim=1
    ).cpu()
    _, counts = rows[:, 5].unique_consecutive(return_counts=True)
    kept = []
    start = 0
    for group in rows.split(counts.tolist()):
        indices = torchvision.ops.nms(group[:, :4], group[:, 4], nms_cfg["iou_thr"])
        kept.append(indices + start)
        start += len(group)

    # Groups are traversed in input order and CPU NMS is stable within a group.
    indices = torch.cat(kept)
    order = rows[indices, 4].argsort(descending=True, stable=True)
    keep = indices[order].to(boxes.device)
    return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep


def block_rpn_nms(boxes, scores, levels, nms_cfg, *, limit):
    if not len(boxes):
        return torch.cat((boxes, scores[:, None]), dim=1), levels
    offsets = levels.to(boxes) * (boxes.max() + 1)
    keep = block_nms(boxes + offsets[:, None], scores, nms_cfg["iou_thr"], limit=limit)
    return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep


def install(cfg, *, training, search):
    from mmdet.models.dense_heads import paploss_rpn_head
    from mmdet.ops import batched_nms
    from mmdet.ops.nms import nms_ext
    from mmdet.ops.roi_align import RoIAlign
    from torch_npu.contrib.module.roi_align import roi_align

    detection = os.getenv("PAP_910B_DETECTION", "base" if search else "both")
    install_detection(detection if training else "base")

    def roi(layer, features, boxes):
        return roi_align(
            features.contiguous(),
            boxes.contiguous(),
            layer.out_size,
            layer.spatial_scale,
            layer.sample_num,
            layer.aligned,
        )

    nms_ext.nms = cpu_nms
    mode = os.getenv("PAP_910B_NMS", "grouped")
    if mode == "hybrid":
        mode = "block" if training else "grouped"
    paploss_rpn_head.batched_nms = batched_nms
    if mode == "grouped":
        paploss_rpn_head.batched_nms = grouped_rpn_nms
    elif mode == "block":
        # Only the RPN consumes a fixed prefix. Never truncate a generic NMS call.
        proposal = cfg.train_cfg.rpn_proposal if training else cfg.test_cfg.rpn
        if proposal.nms_post <= 0:
            raise ValueError("PAP block NMS requires positive RPN proposal limits")
        paploss_rpn_head.batched_nms = partial(block_rpn_nms, limit=proposal.nms_post)
    elif mode != "cpu":
        raise ValueError(f"Unknown PAP_910B_NMS mode: {mode}")
    RoIAlign.forward = roi
