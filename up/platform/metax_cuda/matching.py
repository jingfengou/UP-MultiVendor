"""DETR decoder matching on C500. The assignment solver and losses stay unchanged."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher

from . import _fusion


class DecoderMatcher(HungarianMatcher):
    @torch.no_grad()
    def match_layers(self, outputs, targets):
        logits = outputs["pred_logits"]
        if (
            not logits.is_cuda
            or logits.dtype != torch.float32
            or torch.is_autocast_enabled()
            or torch.jit.is_tracing()
            or not 0 < len(targets) <= 64
            or not outputs.get("aux_outputs")
        ):
            return None
        layers = [outputs, *outputs["aux_outputs"]]
        sizes = [len(t["boxes"]) for t in targets]
        if (
            not 0 < sum(sizes) <= 65535 - len(targets)
            or any(
                t["labels"].dtype != torch.int64
                or t["boxes"].dtype != torch.float32
                or len(t["labels"]) != size
                or t["boxes"].device != logits.device
                or t["labels"].device != logits.device
                for t, size in zip(targets, sizes, strict=True)
            )
            or any(
                p["pred_logits"].shape != logits.shape
                or p["pred_boxes"].shape != (*logits.shape[:2], 4)
                or p["pred_boxes"].dtype != torch.float32
                or p["pred_logits"].dtype != torch.float32
                for p in layers
            )
        ):
            return None
        prob = torch.stack([v["pred_logits"] for v in layers]).softmax(-1)
        target_boxes = torch.cat([t["boxes"] for t in targets])
        # cdist can change its reduction order with matrix size on C500.
        # Call the native path with exactly the reference shape at each layer.
        distances = torch.stack(
            [
                torch.cdist(v["pred_boxes"].flatten(0, 1), target_boxes, p=1)
                for v in layers
            ]
        )
        packed = (
            _fusion.matching_cost(
                prob,
                torch.stack([v["pred_boxes"] for v in layers]),
                torch.cat([t["labels"] for t in targets]),
                target_boxes,
                distances,
                sizes,
                self.cost_bbox,
                self.cost_class,
                self.cost_giou,
            )
            .cpu()
            .numpy()
        )
        if not np.isfinite(packed).all():
            # Preserve the original diagnostics on invalid labels and boxes.
            return None
        ends = np.cumsum([0, *sizes]).tolist()
        pairs = [
            linear_sum_assignment(cost[start:end].T)
            for cost in packed
            for start, end in zip(ends[:-1], ends[1:], strict=True)
        ]
        # Transfer the small assignment indices once, retaining SciPy's ordering.
        indices = torch.from_numpy(np.concatenate(pairs, axis=1)).to(logits.device)
        lengths = [len(src) for src, _ in pairs]
        split = [x.unbind(0) for x in indices.split(lengths, dim=1)]
        batch = len(targets)
        return [split[i : i + batch] for i in range(0, len(split), batch)]
