"""Training-only PAP replacement for RPN and RoI classification/regression losses."""

import torch

from up.models.losses import build_loss
from up.tasks.det.models.losses.parameterized_ap import box_quality, scale_gradient
from up.tasks.det.models.utils.bbox_helper import (
    filter_by_size,
    offset2bbox,
    unnormalize_offset,
)
from up.tasks.det.plugins.faster_rcnn.postprocess import BboxPost, RPNPost


class PAPRPNPost(RPNPost):
    def __init__(self, num_classes, cfg, prefix="RPN"):
        super().__init__(num_classes, cfg, prefix)
        self.pap_loss = build_loss(cfg["pap_loss"])
        self.reg_weight = float(cfg.get("reg_weight", 1.0))
        self.reg_input = cfg.get("reg_input", "giou")
        self.bbox_normalize = cfg.get("bbox_normalize")
        if self.bbox_normalize is None:
            raise ValueError("PAP RPN requires bbox_normalize")

    def _prediction(self, predictions):
        decoded = super()._prediction(predictions)
        means = self.bbox_normalize["means"]
        stds = self.bbox_normalize["stds"]
        return [
            (
                cls,
                unnormalize_offset(loc.reshape(-1, 4), means, stds).view_as(loc),
            )
            for cls, loc in decoded
        ]

    def _loss(self, targets, predictions, input, anchors):
        cls_target = targets[0]
        cls_pred = torch.cat([pair[0] for pair in predictions], 1)
        loc_pred = scale_gradient(
            torch.cat([pair[1] for pair in predictions], 1), self.reg_weight
        )
        batch, count, _ = loc_pred.shape
        quality = loc_pred.new_zeros((batch * count,))
        pos_indices, matched_indices = targets[4:6]
        anchor_ids, flat_ids, targets_per_image = [], [], []
        for image, (positions, matched) in enumerate(zip(pos_indices, matched_indices)):
            if positions.numel() == 0:
                continue
            gt, _ = filter_by_size(input["gt_bboxes"][image], 1)
            anchor_ids.append(positions)
            flat_ids.append(positions + image * count)
            targets_per_image.append(gt[matched, :4])
        if flat_ids:
            # Decode only positive anchors in one pass, preserving image order.
            indices = torch.cat(flat_ids)
            predicted = offset2bbox(
                torch.cat(anchors)[torch.cat(anchor_ids)],
                loc_pred.reshape(-1, 4)[indices],
                means=self.bbox_normalize["means"],
                stds=self.bbox_normalize["stds"],
            )
            quality[indices] = box_quality(
                predicted, torch.cat(targets_per_image), self.reg_input
            )
        labels = cls_target[..., None]
        loss = self.pap_loss(cls_pred, labels, quality.view(batch, count, 1))
        loss = loss + loc_pred.sum() * 0
        return {f"{self.prefix}.pap_loss": loss}


class PAPBboxPost(BboxPost):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.pap_loss = build_loss(cfg["pap_loss"])
        self.reg_weight = float(cfg.get("reg_weight", 1.0))
        self.reg_input = cfg.get("reg_input", "giou")

    def _loss(self, input, rois, cls, loc):
        labels = input["cls_target"]
        positive = labels > 0
        classes = cls.shape[-1]
        # UP labels start at 1. Sigmoid has no background column.
        pap_labels = torch.zeros_like(cls, dtype=torch.float32)
        pap_labels[labels < 0] = -1
        quality = torch.zeros_like(pap_labels)
        if positive.any():
            class_index = labels[positive] - 1
            if (class_index >= classes).any():
                raise ValueError("PAP received a class label outside the sigmoid head")
            pap_labels[positive, class_index] = 1
            locations = loc.view(len(loc), classes, 4)
            selected = scale_gradient(locations[positive, class_index], self.reg_weight)
            selected = unnormalize_offset(
                selected,
                self.cfg["bbox_normalize"]["means"],
                self.cfg["bbox_normalize"]["stds"],
            )
            predicted = offset2bbox(rois[positive, 1:5], selected)
            # UP's sample record contains GT indices in the positive RoI order.
            targets = []
            for gt, record in zip(input["gt_bboxes"], input["sample_record"]):
                if record is not None:
                    valid_gt, _ = filter_by_size(gt, 1)
                    targets.append(valid_gt[record[1], :4])
            target = torch.cat(targets)
            q = box_quality(predicted, target, self.reg_input)
            quality[positive, class_index] = q
        loss = self.pap_loss(cls, pap_labels, quality)
        loss = loss + loc.sum() * 0
        return {
            "sample_record": input["sample_record"],
            "BboxNet.pap_loss": loss,
        }
