"""Contiguous candidate indices for the Ascend YOLO26 detection heads."""

import torch
from torch.nn import functional as F

from up.tasks.det.plugins.yolo26.models.loss import (
    DetectionLoss,
    EndToEndLoss,
    TaskAlignedAssigner,
    complete_iou,
)
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP


class _FlatAssign(TaskAlignedAssigner):
    """Use one ordered list of offsets for both the confidence and IoU tables."""

    def assign(self, scores, boxes, anchors, labels, targets, valid):
        from .yolo_owner import assign

        result = assign(self, scores, boxes, anchors, labels, targets, valid)
        if result is not None:
            return result
        return super().assign(scores, boxes, anchors, labels, targets, valid)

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


class _Positive(torch.autograd.Function):
    """Foreground indices from nonzero are unique, so backward needs no accumulation."""

    @staticmethod
    def forward(ctx, values, positive):
        ctx.shape = values.shape
        ctx.save_for_backward(positive)
        return values.index_select(0, positive)

    @staticmethod
    def backward(ctx, incoming):
        (index,) = ctx.saved_tensors
        grad = incoming.new_zeros(ctx.shape)
        grad.index_copy_(0, index, incoming)
        return grad, None


class _PositiveLoss(DetectionLoss):
    def __init__(self, loss):
        vars(self).update(vars(loss))
        a = loss.assigner
        self.assigner = _FlatAssign(
            a.classes, a.strides, a.stride_ratio, a.topk, a.final_topk, sparse=True
        )

    def __call__(self, predictions, batch, geometry=None):
        if predictions["scores"].device.type != "npu":
            return super().__call__(predictions, batch, geometry)
        losses = torch.zeros(3, device=self.device)
        distances = predictions["boxes"].permute(0, 2, 1).contiguous()
        scores = predictions["scores"].permute(0, 2, 1).contiguous()
        if geometry is None:
            geometry = self.geometry(predictions, batch)
        anchors, strides, size, labels, boxes, valid = geometry
        left, right = distances.chunk(2, dim=-1)
        predicted_boxes = torch.cat((anchors - left, anchors + right), dim=-1)
        target_boxes, target_scores, foreground = self.assigner(
            scores.detach().sigmoid(),
            (predicted_boxes.detach() * strides).type(boxes.dtype),
            anchors * strides,
            labels,
            boxes,
            valid,
        )
        normalizer = max(target_scores.sum(), 1)
        losses[1] = self.bce(scores, target_scores.to(scores.dtype)).sum() / normalizer
        # Gather before the stride and distance arithmetic on the positive rows.
        positive = foreground.reshape(-1).nonzero().reshape(-1).contiguous()
        if len(positive):
            anchors_idx = positive % anchors.shape[0]
            pos_stride = strides.index_select(0, anchors_idx)
            points = anchors.index_select(0, anchors_idx)
            gt = target_boxes.reshape(-1, 4).index_select(0, positive) / pos_stride
            weights = target_scores.sum(-1).view(-1, 1).index_select(0, positive)
            pred = _Positive.apply(predicted_boxes.reshape(-1, 4), positive)
            iou = complete_iou(pred, gt)
            losses[0] = ((1.0 - iou) * weights).sum() / normalizer
            left, right = gt.chunk(2, dim=-1)
            target_distances = (
                torch.cat((points - left, right - points), dim=-1) * pos_stride
            )
            predicted_distances = (
                _Positive.apply(distances.view(-1, 4), positive) * pos_stride
            )
            for tensor in (target_distances, predicted_distances):
                tensor[..., 0::2] /= size[1]
                tensor[..., 1::2] /= size[0]
            l1 = F.l1_loss(predicted_distances, target_distances, reduction="none")
            losses[2] = (l1.mean(-1, keepdim=True) * weights).sum() / normalizer
        losses[0] *= self.hyp.box
        losses[1] *= self.hyp.cls
        losses[2] *= self.hyp.dfl
        return losses * scores.shape[0], losses.detach()


class _SharedLoss(EndToEndLoss):
    def __init__(self, original):
        # Keep the current one-to-many schedule, including resumed training.
        vars(self).update(vars(original))
        self.one2many = _PositiveLoss(original.one2many)
        self.one2one = _PositiveLoss(original.one2one)

    def __call__(self, predictions, batch):
        if isinstance(predictions, tuple):
            predictions = predictions[1]
        first, second = predictions["one2many"], predictions["one2one"]

        def layout(head):
            return [
                (t.shape, t.dtype, t.device) for t in (head["scores"], *head["feats"])
            ]

        if layout(first) != layout(second):
            return super().__call__(predictions, batch)
        geometry = self.one2many.geometry(first, batch)
        many, _ = self.one2many(first, batch, geometry)
        one, metrics = self.one2one(second, batch, geometry)
        return many * self.o2m + one * self.o2o, metrics


def optimize_assignment(model):
    for module in model.modules():
        if not isinstance(module, YOLO26ForUP) or module.task != "detect":
            continue
        module.prepare_criterion()
        criterion = module.network.criterion
        if type(criterion) is EndToEndLoss and all(
            type(loss) is DetectionLoss
            and loss.sparse
            and loss.device.type == "npu"
            and type(loss.assigner) is TaskAlignedAssigner
            and loss.assigner.sparse
            for loss in (criterion.one2many, criterion.one2one)
        ):
            module.network.criterion = _SharedLoss(criterion)
