"""YOLO26 end-to-end box loss and task-aligned target assignment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from up.runtime import get_runtime

from .head import make_anchors


def select_topk_candidates(metrics, topk, eps, topk_mask=None):
    values, indices = torch.topk(metrics, topk, dim=-1, largest=True)
    if topk_mask is None:
        topk_mask = (values.max(-1, keepdim=True).values > eps).expand_as(indices)
    indices.masked_fill_(~topk_mask, 0)
    # Small integer sums are exact in FP32, including duplicate masked indices.
    counts = torch.zeros_like(metrics, dtype=torch.float32)
    counts.scatter_add_(-1, indices, torch.ones_like(indices, dtype=torch.float32))
    counts.masked_fill_(counts > 1, 0)
    return counts.to(metrics.dtype)


def xywh_to_xyxy(boxes):
    centers, half_size = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat((centers - half_size, centers + half_size), dim=-1)


def complete_iou(first, second, eps=1e-7):
    """Complete IoU for corresponding XYXY boxes."""
    x1, y1, x2, y2 = first.chunk(4, dim=-1)
    u1, v1, u2, v2 = second.chunk(4, dim=-1)
    width, height = x2 - x1, y2 - y1 + eps
    other_width, other_height = u2 - u1, v2 - v1 + eps
    intersection = (x2.minimum(u2) - x1.maximum(u1)).clamp_(0) * (
        y2.minimum(v2) - y1.maximum(v1)
    ).clamp_(0)
    iou = intersection / (
        width * height + other_width * other_height - intersection + eps
    )
    diagonal = (
        (x2.maximum(u2) - x1.minimum(u1)).pow(2)
        + (y2.maximum(v2) - y1.minimum(v1)).pow(2)
        + eps
    )
    distance = ((u1 + u2 - x1 - x2).pow(2) + (v1 + v2 - y1 - y2).pow(2)) / 4
    aspect = (4 / math.pi**2) * (
        (other_width / other_height).atan() - (width / height).atan()
    ).pow(2)
    with torch.no_grad():
        aspect_weight = aspect / (aspect - iou + (1 + eps))
    return iou - (distance / diagonal + aspect * aspect_weight)


class TaskAlignedAssigner:
    """Assign grid points using class confidence, CIoU and per-target top-k."""

    def __init__(
        self, classes, strides, stride_ratio, topk, final_topk=None, *, sparse=False
    ):
        self.sparse = sparse
        self.classes = classes
        self.strides = strides
        self.stride_ratio = stride_ratio
        self.topk = topk
        self.final_topk = final_topk or topk
        self.eps = 1e-9

    @torch.no_grad()
    def __call__(self, scores, boxes, anchors, labels, targets, valid):
        if targets.shape[1] == 0:
            return (
                torch.zeros_like(boxes),
                torch.zeros_like(scores),
                torch.zeros_like(scores[..., 0]),
            )
        try:
            return self.assign(scores, boxes, anchors, labels, targets, valid)
        except torch.OutOfMemoryError:
            inputs = (scores, boxes, anchors, labels, targets, valid)
            return tuple(
                x.to(scores.device) for x in self.assign(*(x.cpu() for x in inputs))
            )

    def assign(self, scores, boxes, anchors, labels, targets, valid):
        batch, target_count = targets.shape[:2]
        anchor_count = anchors.shape[0]
        left, right = targets.chunk(2, dim=-1)
        centers = (left + right) / 2
        sizes = right - left
        sizes = torch.where(
            ((sizes < self.strides[0]) * valid).bool(),
            self.strides[1] * self.stride_ratio,
            sizes,
        )
        expanded = xywh_to_xyxy(torch.cat((centers, sizes), dim=-1))
        class_ids = labels.squeeze(-1).long().clamp(min=0)
        kernels = None
        if self.sparse:
            if (
                boxes.is_cuda
                and boxes.dtype == expanded.dtype == torch.float32
                and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and anchors.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.final_topk in (1, self.topk)
                and 0 < batch * target_count <= 65535
                and batch * target_count * anchor_count < 2**31
            ):
                kernels = get_runtime().yolo_kernels
            inside, overlaps, alignment = self._sparse_metrics(
                scores, boxes, anchors, class_ids, targets, valid, expanded, kernels
            )
        else:
            left, right = expanded.reshape(-1, 1, 4).chunk(2, dim=-1)
            deltas = torch.cat((anchors[None] - left, right - anchors[None]), dim=-1)
            inside = (
                deltas.view(batch, target_count, anchor_count, 4).amin(-1).gt_(self.eps)
            )
            candidate = (inside * valid).bool()
            gathered = scores.transpose(1, 2).gather(
                1, class_ids.unsqueeze(-1).expand(-1, -1, anchor_count)
            )
            confidence = torch.where(candidate, gathered, torch.zeros_like(gathered))
            overlaps = boxes.new_zeros((batch, target_count, anchor_count))
            pair_pred = boxes.unsqueeze(1).expand(-1, target_count, -1, -1)[candidate]
            pair_gt = targets.unsqueeze(2).expand(-1, -1, anchor_count, -1)[candidate]
            overlaps[candidate] = complete_iou(pair_gt, pair_pred).squeeze(-1).clamp_(0)
            alignment = confidence.pow(0.5) * overlaps.pow(6.0)
        if kernels is not None:
            indices, foreground, weights = kernels.assign(
                inside, overlaps, alignment, self.topk, self.final_topk, self.eps
            )
            target_boxes = targets.reshape(-1, 4)[indices]
            target_labels = class_ids.reshape(-1)[indices]
            target_scores = weights.new_zeros((batch, anchor_count, self.classes))
            target_scores.scatter_(2, target_labels.unsqueeze(-1), weights)
            return target_boxes, target_scores, foreground
        selected = (
            select_topk_candidates(
                alignment, self.topk, self.eps, valid.expand(-1, -1, self.topk).bool()
            )
            * inside
            * valid
        )
        foreground = selected.sum(-2)
        if foreground.max() > 1:
            best = overlaps.argmax(1, keepdim=True)
            unique = torch.zeros_like(selected).scatter_(1, best, 1)
            selected = torch.where(
                (foreground[:, None] > 1).expand_as(selected), unique, selected
            ).float()
        if self.final_topk != self.topk:
            best = (alignment * selected).topk(self.final_topk, dim=-1).indices
            selected *= torch.zeros_like(selected).scatter_(-1, best, 1.0)
        foreground = selected.sum(-2)
        assigned = selected.argmax(-2)
        flattened = (
            assigned + torch.arange(batch, device=labels.device)[:, None] * target_count
        )
        target_boxes = targets.reshape(-1, 4)[flattened]
        target_labels = labels.long().flatten()[flattened].clamp_(0)
        alignment *= selected
        max_alignment = alignment.amax(dim=-1, keepdim=True)
        max_overlap = (overlaps * selected).amax(dim=-1, keepdim=True)
        normalization = (
            (alignment * max_overlap / (max_alignment + self.eps))
            .amax(-2)
            .unsqueeze(-1)
        )
        if self.sparse:
            # Only one class per anchor has a nonzero weight.
            target_scores = normalization.new_zeros(
                (*target_labels.shape, self.classes)
            )
            weights = normalization * (foreground > 0).unsqueeze(-1)
            target_scores.scatter_(2, target_labels.unsqueeze(-1), weights)
            return target_boxes, target_scores, foreground.bool()
        target_scores = torch.zeros(
            (*target_labels.shape, self.classes),
            device=labels.device,
            dtype=torch.int64,
        ).scatter_(2, target_labels.unsqueeze(-1), 1)
        target_scores = torch.where(foreground[:, :, None] > 0, target_scores, 0)
        return target_boxes, target_scores * normalization, foreground.bool()

    def _sparse_metrics(
        self, scores, boxes, anchors, class_ids, targets, valid, expanded, kernels=None
    ):
        """Evaluate each valid (image, target, anchor) pair once."""
        if kernels is not None:
            inside = kernels.inside(
                anchors.float().contiguous(),
                expanded.contiguous(),
                valid.bool().contiguous(),
                self.eps,
            )
            # Autocast promotes the square root in confidence.pow(0.5) to
            # FP32. Outside autocast the FP16 path rounds earlier.
            if scores.dtype == torch.float32 or (
                scores.dtype == torch.float16 and torch.is_autocast_enabled()
            ):
                overlaps, alignment = kernels.metrics(
                    inside,
                    targets.contiguous(),
                    boxes.contiguous(),
                    class_ids.contiguous(),
                    scores.contiguous(),
                )
                return inside, overlaps, alignment
            candidates = inside
        else:
            x, y = anchors.unbind(-1)
            left, top, right, bottom = expanded.unbind(-1)
            inside = (x - left[..., None]) > self.eps
            inside.logical_and_((right[..., None] - x) > self.eps)
            inside.logical_and_((y - top[..., None]) > self.eps)
            inside.logical_and_((bottom[..., None] - y) > self.eps)
            candidates = inside & valid.bool()
        image, target, anchor = candidates.nonzero(as_tuple=True)
        confidence = scores[image, anchor, class_ids[image, target]]
        iou = complete_iou(targets[image, target], boxes[image, anchor])
        iou = iou.squeeze(-1).clamp_(0).to(boxes.dtype)
        overlaps = boxes.new_zeros(inside.shape)
        overlaps[image, target, anchor] = iou
        metric = confidence.pow(0.5) * iou.pow(6.0)
        alignment = metric.new_zeros(inside.shape)
        alignment[image, target, anchor] = metric
        return (
            inside
            if kernels is not None
            else inside.to(torch.promote_types(anchors.dtype, expanded.dtype)),
            overlaps,
            alignment,
        )


class DetectionLoss:
    def __init__(self, network, topk, final_topk=None, *, sparse=False):
        self.sparse = sparse
        self.hyp = network.args
        head = network.model[-1]
        self.stride = head.stride
        self.device = next(network.parameters()).device
        self.assigner = TaskAlignedAssigner(
            head.nc,
            self.stride.tolist(),
            self.hyp.stride_ratio,
            topk,
            final_topk,
            sparse=sparse,
        )
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def targets(self, batch, batch_size, scale):
        values = torch.cat(
            (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]),
            dim=1,
        ).to(self.device)
        if not len(values):
            return torch.zeros(batch_size, 0, 5, device=self.device)
        if self.sparse:
            # Keep the original annotation order even for interleaved images.
            image = values[:, 0].long()
            sorted_image, order = image.sort(stable=True)
            counts = torch.bincount(image, minlength=batch_size)
            starts = counts.cumsum(0) - counts
            slots = torch.arange(len(values), device=self.device) - starts[sorted_image]
            output = torch.zeros(batch_size, counts.max(), 5, device=self.device)
            output[sorted_image, slots] = values[order, 1:].to(output.dtype)
        else:
            _, counts = values[:, 0].unique(return_counts=True)
            output = torch.zeros(
                batch_size, counts.to(torch.int32).max(), 5, device=self.device
            )
            for index in range(batch_size):
                matches = values[:, 0] == index
                if matches.any():
                    output[index, : matches.sum()] = values[matches, 1:]
        output[..., 1:5] = xywh_to_xyxy(output[..., 1:5].mul_(scale))
        return output

    def geometry(self, predictions, batch):
        scores = predictions["scores"]
        features = predictions["feats"]
        anchors, strides = make_anchors(features, self.stride)
        size = (
            torch.tensor(features[0].shape[2:], device=self.device, dtype=scores.dtype)
            * self.stride[0]
        )
        targets = self.targets(batch, scores.shape[0], size[[1, 0, 1, 0]])
        labels, boxes = targets.split((1, 4), dim=2)
        valid = boxes.sum(2, keepdim=True).gt_(0)
        return anchors, strides, size, labels, boxes, valid

    def __call__(self, predictions, batch, geometry=None):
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
        if self.sparse and foreground.is_cuda:
            # The five gathers below use the same row-major coordinates.
            # Resolve the dynamic output size just once on C500.
            foreground = foreground.nonzero(as_tuple=True)
            has_boxes = len(foreground[0]) > 0
        else:
            has_boxes = foreground.sum()
        if has_boxes:
            target_boxes = target_boxes / strides
            weights = target_scores.sum(-1)[foreground].unsqueeze(-1)
            iou = complete_iou(predicted_boxes[foreground], target_boxes[foreground])
            losses[0] = ((1.0 - iou) * weights).sum() / normalizer
            left, right = target_boxes.chunk(2, dim=-1)
            target_distances = (
                torch.cat((anchors - left, right - anchors), dim=-1) * strides
            )
            predicted_distances = distances * strides
            for tensor in (target_distances, predicted_distances):
                tensor[..., 0::2] /= size[1]
                tensor[..., 1::2] /= size[0]
            l1 = F.l1_loss(
                predicted_distances[foreground],
                target_distances[foreground],
                reduction="none",
            )
            losses[2] = (l1.mean(-1, keepdim=True) * weights).sum() / normalizer
        losses[0] *= self.hyp.box
        losses[1] *= self.hyp.cls
        losses[2] *= self.hyp.dfl
        return losses * scores.shape[0], losses.detach()


class EndToEndLoss:
    def __init__(self, network, *, sparse=False):
        self.hyp = network.args
        self.one2many = DetectionLoss(network, 10, sparse=sparse)
        self.one2one = DetectionLoss(network, self.hyp.topk, 1, sparse=sparse)
        self.updates = 0
        self.o2m_copy = 0.8
        self.o2m = 1.0 if self.hyp.o2m == 1.0 else self.o2m_copy
        self.o2o = 1.0 if self.hyp.o2m == 1.0 else 1.0 - self.o2m

    def __call__(self, predictions, batch):
        if isinstance(predictions, tuple):
            predictions = predictions[1]
        first, second = predictions["one2many"], predictions["one2one"]
        shared = None
        if self.one2many.sparse and first["scores"].is_cuda:
            # The second head receives detached views of the same features.
            # Reuse only geometry and labels, never per-head assignments.
            def layout(pred):
                return [
                    (x.shape, x.dtype, x.device)
                    for x in (pred["scores"], *pred["feats"])
                ]

            if layout(first) == layout(second):
                shared = self.one2many.geometry(first, batch)
        many, _ = self.one2many(first, batch, shared)
        one, metrics = self.one2one(second, batch, shared)
        return many * self.o2m + one * self.o2o, metrics

    def update(self):
        self.updates += 1
        self.o2m = (
            max(1 - self.updates / (self.hyp.epochs - 1), 0)
            * (self.o2m_copy - self.hyp.o2m)
            + self.hyp.o2m
        )
        self.o2o = max(1 - self.o2m, 0)


def build_detection_loss(network, *, sparse=False):
    return EndToEndLoss(network, sparse=sparse)
