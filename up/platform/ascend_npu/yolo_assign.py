"""Contiguous candidate indices for the Ascend YOLO26 detection heads."""

import torch

from up.tasks.det.plugins.yolo26.models.loss import TaskAlignedAssigner, complete_iou
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP


class _FlatAssign(TaskAlignedAssigner):
    """Use one ordered list of offsets for both the confidence and IoU tables."""

    def _sparse_metrics(
        self, scores, boxes, anchors, class_ids, targets, valid, expanded, kernels=None
    ):
        if scores.device.type != "npu" or kernels is not None:
            return super()._sparse_metrics(
                scores, boxes, anchors, class_ids, targets, valid, expanded, kernels
            )
        x, y = anchors.unbind(-1)
        left, top, right, bottom = expanded.unbind(-1)
        inside = (x - left[..., None]) > self.eps
        inside.logical_and_((right[..., None] - x) > self.eps)
        inside.logical_and_((y - top[..., None]) > self.eps)
        inside.logical_and_((bottom[..., None] - y) > self.eps)

        # Slicing the three strided columns from nonzero is expensive on CANN.
        # Linear offsets preserve the image, target, anchor traversal order.
        mask = inside & valid.bool()
        offsets = mask.flatten().nonzero().flatten().contiguous()
        target = offsets // mask.size(2)
        image = target // mask.size(1)
        anchor = offsets - target * mask.size(2) + image * mask.size(2)
        labels = class_ids.flatten().index_select(0, target)
        confidence = scores.flatten().index_select(0, anchor * self.classes + labels)
        actual = targets.reshape(-1, 4).index_select(0, target)
        predicted = boxes.reshape(-1, 4).index_select(0, anchor)
        iou = complete_iou(actual, predicted).squeeze(-1).clamp_(0).to(boxes.dtype)
        metric = confidence.pow(0.5) * iou.pow(6.0)
        overlaps = boxes.new_zeros(inside.shape)
        alignment = metric.new_zeros(inside.shape)
        overlaps.view(-1)[offsets] = iou
        alignment.view(-1)[offsets] = metric
        return (
            inside.to(torch.promote_types(anchors.dtype, expanded.dtype)),
            overlaps,
            alignment,
        )


def optimize_assignment(model):
    for module in model.modules():
        if not isinstance(module, YOLO26ForUP) or module.task != "detect":
            continue
        module.prepare_criterion()
        criterion = module.network.criterion
        for loss in (criterion.one2many, criterion.one2one):
            a = loss.assigner
            if type(a) is TaskAlignedAssigner and a.sparse:
                loss.assigner = _FlatAssign(
                    a.classes,
                    a.strides,
                    a.stride_ratio,
                    a.topk,
                    a.final_topk,
                    sparse=True,
                )
