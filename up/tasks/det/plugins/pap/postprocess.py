"""Training-only PAP replacement for RPN and RoI classification/regression losses."""

import gc

import torch

from up.models.losses import build_loss
from up.runtime import get_runtime
from up.tasks.det.models.losses.parameterized_ap import box_quality, scale_gradient
from up.tasks.det.models.postprocess.roi_supervisor import RpnSupervisor
from up.tasks.det.models.utils.bbox_helper import (
    filter_by_size,
    offset2bbox,
    unnormalize_offset,
)
from up.tasks.det.plugins.faster_rcnn.postprocess import BboxPost, RPNPost
from up.utils.general.global_flag import ALIGNED_FLAG
from up.utils.general.hook_helper import Hook
from up.utils.general.registry_factory import HOOK_REGISTRY


@HOOK_REGISTRY.register("pap_overlap")
class PAPOverlap(Hook):
    """Record when GT is ready, before the backbone fills the main stream."""

    def __init__(self, runner, freeze_gc=False):
        super().__init__(runner)
        self.device = runner.runtime.module
        self.stream = self.device.Stream() if runner.device.type == "mlu" else None
        self.freeze_gc = freeze_gc
        self.frozen = False

    def before_train(self):
        if self.freeze_gc and not gc.get_freeze_count():
            gc.freeze()
            self.frozen = True

    def after_train(self):
        if self.frozen:
            gc.unfreeze()
            self.frozen = False

    def before_forward(self, cur_iter, batch):
        if self.stream is not None:
            self.stream.wait_stream(self.device.current_stream())
            batch["_pap_stream"] = self.stream
            batch["_pap_targets"] = {}


def _record_stream(values, stream):
    for item in values:
        if isinstance(item, (list, tuple)):
            _record_stream(item, stream)
        elif torch.is_tensor(item) and item.device.type == "mlu":
            item.record_stream(stream)


def _positive_targets(gt_boxes, matched):
    """Restore image and filtered GT order shared by the two PAP losses."""
    if gt_boxes[0].device.type != "cpu":
        gather = getattr(get_runtime().native_ops, "positive_targets", None)
        if gather is not None:
            return gather(gt_boxes, matched)
    images, boxes = [], []
    for image, (gt, ids) in enumerate(zip(gt_boxes, matched)):
        if ids is not None and ids.numel():
            valid_gt, _ = filter_by_size(gt, 1)
            images.append(torch.full_like(ids, image))
            boxes.append(valid_gt[ids, :4])
    return torch.cat(images), torch.cat(boxes)


def _decoded_quality(boxes, offsets, target, normalization, kind):
    deltas = unnormalize_offset(offsets, normalization["means"], normalization["stds"])
    if (
        kind == "giou"
        and ALIGNED_FLAG.offset == 0
        and deltas.device.type == "mlu"
        and deltas.dtype == torch.float32
        and boxes.dtype == target.dtype == deltas.dtype
    ):
        fused = getattr(get_runtime().native_ops, "decoded_giou", None)
        if fused is not None:
            return fused(boxes, deltas, target)
    return box_quality(offset2bbox(boxes, deltas), target, kind)


class PAPRPNPost(RPNPost):
    def __init__(self, num_classes, cfg, prefix="RPN"):
        super().__init__(num_classes, cfg, prefix)
        self._grid_key = None
        self.pap_loss = build_loss(cfg["pap_loss"])
        self.reg_weight = float(cfg.get("reg_weight", 1.0))
        self.reg_input = cfg.get("reg_input", "giou")
        self.bbox_normalize = cfg.get("bbox_normalize")
        if self.bbox_normalize is None:
            raise ValueError("PAP RPN requires bbox_normalize")

    def _prepare(self, input, predictions, shapes):
        stream = input.pop("_pap_stream", None)
        if (
            stream is None
            or not self.training
            or type(self.supervisor) is not RpnSupervisor
        ):
            return super()._prepare(input, predictions, shapes)

        # MaxIoU assignment depends on GT and grid shapes, never on logits.
        device = get_runtime().module
        main = device.current_stream()
        with device.stream(stream):
            key = (predictions[0][0].device, tuple(shapes), ALIGNED_FLAG.offset)
            if self._grid_key != key:
                self._grid = self.anchor_generator.get_anchors(shapes, device=key[0])
                self._grid_key = key
            targets = self._targets(self._grid, input, None)
        main.wait_stream(stream)
        _record_stream((self._grid, targets), main)
        _record_stream(input["_pap_targets"].values(), main)
        return self._grid, targets

    def _prediction(self, predictions):
        decoded = super()._prediction(predictions)
        ref = decoded[0][1]
        means = ref.new_tensor(self.bbox_normalize["means"]).reshape(-1, 4)
        stds = ref.new_tensor(self.bbox_normalize["stds"]).reshape(-1, 4)
        return [
            (cls, (loc.reshape(-1, 4) * stds + means).view_as(loc))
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
        if any(x.numel() for x in pos_indices):
            anchor_ids = torch.cat(pos_indices)
            positives = input.get("_pap_targets", {}).get("rpn")
            if positives is None:
                positives = _positive_targets(input["gt_bboxes"], matched_indices)
            images, matched_gt = positives
            indices = anchor_ids + images * count
            quality[indices] = _decoded_quality(
                torch.cat(anchors)[anchor_ids],
                loc_pred.reshape(-1, 4)[indices],
                matched_gt,
                self.bbox_normalize,
                self.reg_input,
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
        positive = (labels > 0).nonzero().flatten()
        classes = cls.shape[-1]
        # UP labels start at 1. Sigmoid has no background column.
        pap_labels = torch.zeros_like(cls, dtype=torch.float32)
        pap_labels.masked_fill_((labels < 0)[:, None], -1)
        quality = torch.zeros_like(pap_labels)
        if positive.numel():
            class_index = labels[positive] - 1
            if (class_index >= classes).any():
                raise ValueError("PAP received a class label outside the sigmoid head")
            pap_labels[positive, class_index] = 1
            locations = loc.view(len(loc), classes, 4)
            selected = scale_gradient(locations[positive, class_index], self.reg_weight)
            positives = input.get("_pap_targets", {}).get("roi")
            if positives is None:
                matched = [
                    r[1] if r is not None else None for r in input["sample_record"]
                ]
                positives = _positive_targets(input["gt_bboxes"], matched)
            _, target = positives
            q = _decoded_quality(
                rois[positive, 1:5],
                selected,
                target,
                self.cfg["bbox_normalize"],
                self.reg_input,
            )
            quality[positive, class_index] = q
        input.pop("_pap_targets", None)
        loss = self.pap_loss(cls, pap_labels, quality)
        loss = loss + loc.sum() * 0
        return {
            "sample_record": input["sample_record"],
            "BboxNet.pap_loss": loss,
        }
