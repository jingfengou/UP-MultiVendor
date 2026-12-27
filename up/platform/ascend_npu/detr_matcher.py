"""Batch the DETR decoder costs on NPU and transfer once for assignment."""

from itertools import accumulate

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from up.tasks.det.plugins.detr.official.box_ops import box_cxcywh_to_xyxy
from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher


def _area(extents):
    return extents[..., 0] * extents[..., 1]


def _giou(boxes, targets):
    a, b = box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(targets)[:, None]
    lo, hi = a[..., :2], a[..., 2:]
    p, q = b[..., :2], b[..., 2:]
    intersection = _area((torch.minimum(hi, q) - torch.maximum(lo, p)).clamp_min(0))
    union = _area(hi - lo) + _area(q - p) - intersection
    enclosure = _area((torch.maximum(hi, q) - torch.minimum(lo, p)).clamp_min(0))
    return intersection / union - (enclosure - union) / enclosure


class DecoderMatcher(HungarianMatcher):
    """Only build costs between a query and labels in the same image."""

    @torch.no_grad()
    def match_layers(self, outputs, targets):
        scores = outputs["pred_logits"]
        counts = [len(t["boxes"]) for t in targets]
        if (
            scores.device.type != "npu"
            or scores.dtype != torch.float32
            or torch.is_autocast_enabled("npu")
            or not outputs.get("aux_outputs")
            or not 0 < sum(counts) <= 2048
            or any(
                t["labels"].dtype != torch.long or t["boxes"].dtype != torch.float32
                for t in targets
            )
        ):
            return None
        layers = (outputs, *outputs["aux_outputs"])
        queries = scores.size(1)
        image = torch.tensor(
            [i for i, count in enumerate(counts) for _ in range(count)],
            device=scores.device,
        )
        labels = torch.cat([t["labels"] for t in targets])
        truth = torch.cat([t["boxes"] for t in targets])
        logits = torch.cat([layer["pred_logits"] for layer in layers], 1)
        # Keep each target's scores across all layers and queries contiguous.
        probability = logits.softmax(-1).transpose(1, 2).contiguous()[image, labels]
        all_boxes = torch.cat([layer["pred_boxes"] for layer in layers], 1)
        boxes = all_boxes.index_select(0, image)
        cost = self.cost_bbox * torch.cdist(boxes, truth[:, None], p=1).squeeze(-1)
        cost = (
            cost - self.cost_class * probability - self.cost_giou * _giou(boxes, truth)
        )

        matrices = cost.cpu().numpy().T.reshape(len(layers), queries, -1)
        if not np.isfinite(matrices).all():
            return None
        edges = list(accumulate(counts, initial=0))
        return [
            [
                tuple(
                    torch.from_numpy(ids)
                    for ids in linear_sum_assignment(matrix[:, left:right])
                )
                for left, right in zip(edges[:-1], edges[1:], strict=True)
            ]
            for matrix in matrices
        ]
