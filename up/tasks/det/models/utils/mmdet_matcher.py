"""Continuous-coordinate MaxIoU assignment for the PAP training recipe."""

import torch

from up.utils.general.registry_factory import MATCHER_REGISTRY

from .matcher import MaxIoUMatcher


@MATCHER_REGISTRY.register("mmdet_max_iou")
class MMDetMaxIoUMatcher(MaxIoUMatcher):
    """Use the author's threshold and tie rules, with UP's zero-based targets."""

    @staticmethod
    def overlaps(boxes, gt):
        """Return [..., ground truth, proposal] IoU without inclusive-pixel offsets."""
        x1, y1, x2, y2 = boxes[..., :4].unbind(-1)
        a, b, c, d = gt[..., :4].unbind(-1)
        area = (x2 - x1) * (y2 - y1)
        gt_area = (c - a) * (d - b)
        w = torch.minimum(x2.unsqueeze(-2), c.unsqueeze(-1)) - torch.maximum(
            x1.unsqueeze(-2), a.unsqueeze(-1)
        )
        h = torch.minimum(y2.unsqueeze(-2), d.unsqueeze(-1)) - torch.maximum(
            y1.unsqueeze(-2), b.unsqueeze(-1)
        )
        intersection = w.clamp_min_(0).mul_(h.clamp_min_(0))
        union = area.unsqueeze(-2) + gt_area.unsqueeze(-1) - intersection
        return intersection / union.clamp_min_(1e-6)

    def assign(self, scores):
        """Operate on per-image or batched scores. Padded GT rows have score -1."""
        if not scores.size(-2) or not scores.size(-1):
            best = scores.new_zeros(scores.shape[:-2] + scores.shape[-1:])
            return torch.full_like(best, self.NEGATIVE_TARGET, dtype=torch.long), best
        best, indices = scores.max(-2)
        match = torch.where(
            best >= self.positive_iou_thresh,
            indices,
            torch.where(
                best < self.negative_iou_thresh,
                self.NEGATIVE_TARGET,
                self.IGNORE_TARGET,
            ),
        )
        if self.allow_low_quality_match:
            # For each GT keep all exact ties at its maximum. Later GT wins if
            # two GTs both claim a proposal, as in MMDetection's assignment loop.
            top = scores.amax(-1, keepdim=True)
            tied = (scores == top) & (top >= self.low_quality_thresh)
            ids = torch.arange(scores.size(-2), dtype=torch.int32, device=scores.device)
            forced = torch.where(tied, ids[:, None], -1).amax(-2)
            match = torch.where(forced >= 0, forced, match)
        return match, best.clamp_min(0)

    def match(
        self, candidate_boxes, gt_bboxes, gt_ignores=None, return_max_overlaps=False
    ):
        # The PAP recipe sets ignore_iof_thr=-1 for both stages.
        targets, best = self.assign(self.overlaps(candidate_boxes, gt_bboxes))
        return (targets, best) if return_max_overlaps else targets
