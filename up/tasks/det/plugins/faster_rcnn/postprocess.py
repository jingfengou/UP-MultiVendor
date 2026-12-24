"""UP-registered Faster R-CNN proposal and detection post-processing."""

import copy
from collections import Counter

import torch
from torch import nn

from up.extensions import nms
from up.models.losses import build_loss
from up.runtime import get_runtime
from up.tasks.det.models.postprocess.roi_predictor import (
    RoiPredictor,
    build_roi_predictor,
)
from up.tasks.det.models.postprocess.roi_supervisor import build_roi_supervisor
from up.tasks.det.models.utils.anchor_generator import build_anchor_generator
from up.tasks.det.models.utils.bbox_helper import (
    clip_bbox,
    offset2bbox,
)
from up.utils.general.global_flag import ALIGNED_FLAG
from up.utils.general.registry_factory import (
    BBOX_PREDICTOR_REGISTRY,
    MODULE_PROCESS_REGISTRY,
    ROI_PREDICTOR_REGISTRY,
)


def _grouped_nms(tensor):
    if (
        tensor.device.type == "cpu"
        or tensor.dtype != torch.float32
        or ALIGNED_FLAG.offset not in (0, 1)
    ):
        return None
    return getattr(get_runtime().native_ops, "grouped_nms", None)


@ROI_PREDICTOR_REGISTRY.register("faster")
class FasterRoiPredictor(RoiPredictor):
    """Avoid per-image boolean gathers when all clipped RPN boxes pass the filter."""

    @torch.no_grad()
    def predict(self, mlvl_anchors, mlvl_preds, image_info, return_pos_inds=None):
        op = _grouped_nms(mlvl_preds[0][0]) if mlvl_preds else None
        if (
            op is not None
            and not return_pos_inds
            and self.share_location
            and self.clip_box
            and self.pre_nms_score_thresh <= 0
            and self.pre_nms_top_n > 0
            and self.nms_cfg
            and self.nms_cfg["type"] == "naive"
            and 0 <= self.nms_cfg["nms_iou_thresh"] <= 1
            and all(s.shape[-1] == 1 and s.numel() for s, _ in mlvl_preds)
        ):
            proposals = self._batched_proposals(
                mlvl_anchors, mlvl_preds, image_info, op
            )
            if proposals is not None:
                if self.merger is not None:
                    proposals = self.merger.merge(proposals)
                return {"dt_bboxes": proposals}
        return super().predict(mlvl_anchors, mlvl_preds, image_info, return_pos_inds)

    def _batched_proposals(self, anchors, predictions, info, op):
        scores, offsets = zip(*predictions)
        k = min(max(map(len, anchors)), self.pre_nms_top_n)
        batch = len(info)
        groups = len(anchors) * batch
        prepare = None
        if scores[0].device.type != "cpu" and self.roi_min_size == 0:
            # Old native binaries only support inclusive coordinates.
            name = "rpn_proposals_aligned" if ALIGNED_FLAG.aligned else "rpn_proposals"
            prepare = getattr(get_runtime().native_ops, name, None)
        if prepare is not None and all(
            x.dtype == torch.float32 for x in (*anchors, *offsets, *scores)
        ):
            bounds = []
            for image in info:
                h, w = image[:2]
                dw, dh = image[6:8] if len(image) >= 8 else (0, 0)
                offset = ALIGNED_FLAG.offset
                bounds.append([[w - offset + dw, h - offset + dh]])
            dets = prepare(anchors, offsets, scores, anchors[0].new_tensor(bounds), k)
            if dets is None:
                return None
        else:
            scores = torch.cat(scores, dim=1)
            boxes = self.regression(
                torch.cat(anchors), (scores, torch.cat(offsets, dim=1)), info
            )
            for b, image in enumerate(info):
                clip_bbox(boxes[b], image)
            wh = boxes[..., 2:] - boxes[..., :2] + ALIGNED_FLAG.offset
            if not ((wh > self.roi_min_size).all() & scores.isfinite().all()):
                return None

            dets = boxes.new_zeros((groups, k, 5))
            start = 0
            for level, anchor in enumerate(anchors):
                end = start + len(anchor)
                n = min(k, len(anchor))
                for b in range(batch):
                    conf, order = (
                        scores[b, start:end, 0].contiguous().topk(n, sorted=True)
                    )
                    xyxy = boxes[b, start:end].index_select(0, order)
                    dets[level * batch + b, :n] = torch.cat((xyxy, conf[:, None]), 1)
                start = end

        ranks = torch.arange(k, 0, -1, device=dets.device, dtype=dets.dtype)
        ranks = ranks.expand(groups, 1, k).contiguous()
        if prepare is not None and ALIGNED_FLAG.offset == 0:
            # The native filter pads short proposal lists with zero-area boxes.
            valid = (dets[..., 2:4] > dets[..., :2]).all(2)
            ranks.masked_fill_(~valid[:, None], 0)
        for level, anchor in enumerate(anchors):
            if len(anchor) < k:
                ranks[level * batch : (level + 1) * batch, :, len(anchor) :] = 0

        limit = min(k, self.post_nms_top_n) if self.post_nms_top_n > 0 else k
        keep = op(dets[..., :4], ranks, self.nms_cfg["nms_iou_thresh"], limit)
        if not keep.numel():
            return None
        group, _, index = keep.long().unbind(1)
        selected = dets[group, index]
        image = (group % batch).to(selected)[:, None]
        return torch.cat((image, selected, torch.ones_like(image)), 1)

    def single_level_predict(
        self, anchors, preds, image_info, num_points, return_pos_inds=None
    ):
        scores = preds[0]
        if (
            return_pos_inds
            or scores.shape[-1] != 1
            or not self.share_location
            or not self.clip_box
            or self.pre_nms_score_thresh > 0
            or self.pre_nms_top_n <= 0
            or self.nms_cfg is None
            or not scores.numel()
        ):
            return super().single_level_predict(
                anchors, preds, image_info, num_points, return_pos_inds
            )

        boxes = self.regression(anchors, preds, image_info)
        for b in range(len(boxes)):
            clip_bbox(boxes[b], image_info[b])
        wh = boxes[..., 2:] - boxes[..., :2] + ALIGNED_FLAG.offset
        if not ((wh > self.roi_min_size).all() & torch.isfinite(scores).all()):
            return super().single_level_predict(
                anchors, preds, image_info, num_points, return_pos_inds
            )

        results = []
        k = min(scores.shape[1], self.pre_nms_top_n)
        for b in range(len(boxes)):
            score, order = scores[b, :, 0].contiguous().topk(k, sorted=True)
            dets = torch.cat((boxes[b].index_select(0, order), score[:, None]), dim=1)
            dets, _ = nms(dets, self.nms_cfg)
            if self.post_nms_top_n > 0:
                dets = dets[: self.post_nms_top_n]
            batch = dets.new_full((len(dets), 1), b)
            results.append(torch.cat((batch, dets, dets.new_ones((len(dets), 1))), 1))
        return torch.cat(results, dim=0)


@MODULE_PROCESS_REGISTRY.register("rpn_post")
class RPNPost(nn.Module):
    def __init__(self, num_classes, cfg, prefix="RPN"):
        super().__init__()
        self.prefix = prefix
        self.num_classes = num_classes
        self.anchor_generator = build_anchor_generator(cfg["anchor_generator"])
        self.supervisor = build_roi_supervisor(cfg["roi_supervisor"])
        self.cls_loss = build_loss(cfg["cls_loss"])
        self.loc_loss = build_loss(cfg["loc_loss"])
        self.train_predictor = self._predictor(cfg, "train")
        self.test_predictor = self._predictor(cfg, "test")

    @staticmethod
    def _predictor(cfg, phase):
        return build_roi_predictor(cfg[phase]["roi_predictor"])

    def _flatten(self, predictions, strides):
        flattened, shapes = [], []
        for (cls, loc), stride in zip(predictions, strides):
            batch, _, height, width = cls.shape
            count = height * width * self.anchor_generator.num_anchors
            cls = cls.permute(0, 2, 3, 1).contiguous().view(batch, count, -1)
            loc = loc.permute(0, 2, 3, 1).contiguous().view(batch, count, -1)
            flattened.append((cls, loc))
            shapes.append((height, width, count, int(stride)))
        return flattened, shapes

    def _targets(self, anchors, input, predictions):
        return self.supervisor.get_targets(anchors, input, predictions)

    def _prediction(self, predictions):
        if self.cls_loss.activation_type == "sigmoid":
            return [(cls.sigmoid(), loc) for cls, loc in predictions]
        return [(cls.softmax(-1), loc) for cls, loc in predictions]

    def _loss(self, targets, predictions, input, anchors):
        cls_target, loc_target, cls_mask, loc_mask = targets[:4]
        cls_pred = torch.cat([pair[0] for pair in predictions], 1)
        loc_pred = torch.cat([pair[1] for pair in predictions], 1)
        sampled_count = max(1, int(cls_mask.sum()))
        cls_loss = self.cls_loss(
            cls_pred, cls_target, normalizer_override=sampled_count
        )
        if loc_mask.any():
            loc_loss = self.loc_loss(
                loc_pred[loc_mask],
                loc_target[loc_mask],
                normalizer_override=sampled_count,
            )
        else:
            loc_loss = loc_pred.sum() * 0
        return {
            f"{self.prefix}.cls_loss": cls_loss,
            f"{self.prefix}.loc_loss": loc_loss,
        }

    def _prepare(self, input, predictions, shapes):
        anchors = self.anchor_generator.get_anchors(
            shapes, device=predictions[0][0].device
        )
        targets = self._targets(anchors, input, predictions) if self.training else None
        return anchors, targets

    def forward(self, input):
        predictions, shapes = self._flatten(input["preds"], input["strides"])
        anchors, targets = self._prepare(input, predictions, shapes)
        output = {}
        if self.training:
            output.update(self._loss(targets, predictions, input, anchors))
            predictor = self.train_predictor
        else:
            predictor = self.test_predictor
        proposals = predictor.predict(
            anchors, self._prediction(predictions), input["image_info"]
        )
        output.update(proposals)
        output["rpn_dt_bboxes"] = output["dt_bboxes"]
        return output


@MODULE_PROCESS_REGISTRY.register("bbox_post")
class BboxPost(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.predictor = BBOX_PREDICTOR_REGISTRY.build(cfg["bbox_predictor"])
        self.cls_loss = build_loss(cfg["cls_loss"])
        self.loc_loss = build_loss(cfg["loc_loss"])

    def _predict(self, rois, cls, loc, image_info):
        if self.cls_loss.activation_type == "sigmoid":
            cls = cls.sigmoid()
            start = 0
        else:
            cls = cls.softmax(-1)
            start = 1
        return self.predictor.predict(rois, (cls, loc), image_info, start)

    def forward(self, input):
        cls, loc = input["bbox_preds"]
        recover = input["recover_inds"]
        cls, loc = cls[recover].float(), loc[recover].float()
        rois = input["rois"][recover]
        if not self.training:
            return self._predict(rois, cls, loc, input["image_info"])
        return self._loss(input, rois, cls, loc)

    def _loss(self, input, rois, cls, loc):
        labels = input["cls_target"]
        if not labels.numel():
            return {
                "sample_record": input["sample_record"],
                "BboxNet.cls_loss": cls.sum() * 0,
                "BboxNet.loc_loss": loc.sum() * 0,
            }
        cls_loss = self.cls_loss(cls, labels)
        classes = loc.shape[1] // 4
        location = loc.view(len(loc), classes, 4)
        if self.cfg.get("share_location"):
            indices = torch.zeros_like(labels)
        elif self.cls_loss.activation_type == "sigmoid":
            indices = (labels - 1).clamp(0, classes - 1)
        else:
            indices = labels.clamp(0, classes - 1)
        selected = location[torch.arange(len(loc), device=loc.device), indices]
        # Original UP normalizes regression by all sampled RoIs.
        loc_loss = self.loc_loss(
            selected * input["loc_weight"],
            input["loc_target"],
            normalizer_override=labels.numel(),
        )
        return {
            "sample_record": input["sample_record"],
            "BboxNet.cls_loss": cls_loss,
            "BboxNet.loc_loss": loc_loss,
        }


@BBOX_PREDICTOR_REGISTRY.register("faster")
class BboxPredictor:
    """Decode each class and run UP NMS in descending class-score order."""

    def __init__(
        self,
        bbox_normalize,
        bbox_score_thresh,
        top_n,
        nms,
        share_location=False,
        pre_nms_candidates=0,
    ):
        self.bbox_normalize = bbox_normalize
        self.threshold = bbox_score_thresh
        self.top_n = top_n
        self.nms = nms
        self.share_location = share_location
        self.pre_nms_candidates = pre_nms_candidates

    def _batched_prefix(self, rois, scores, location, info, op, start_index=1):
        foreground = scores[:, start_index:]
        classes = foreground.size(1)
        # A lower-ranked tie cannot change any strictly higher detection.
        # Retry a larger prefix only when suppression leaves too few boxes.
        for k in (self.pre_nms_candidates, 2 * self.pre_nms_candidates):
            if k >= foreground.numel():
                break
            values, ids = foreground.flatten().topk(k + 1, sorted=True)
            labels = ids[:k] % classes + 1
            rows = ids[:k] // classes
            columns = labels + start_index - 1
            offsets = location.reshape(len(rois), -1, 4)[rows, columns]
            boxes = offset2bbox(rois[rows, 1:5], offsets, **self.bbox_normalize)
            boxes = clip_bbox(boxes, info)
            ranks = torch.arange(k, 0, -1, device=boxes.device, dtype=boxes.dtype)
            cls = torch.arange(1, classes + 1, device=labels.device)
            confidence = (cls[:, None] == labels) * ranks
            kept = op(
                boxes[None], confidence[None], self.nms["nms_iou_thresh"], self.top_n
            )
            # The full sigmoid path only sorts when it drops at least one box.
            needed = self.top_n + int(start_index == 0)
            if len(kept) < needed:
                continue
            ranked = kept[:, 2].long().topk(needed, largest=False).values
            order = ranked[: self.top_n]
            ties = (values[:-1] == values[1:]) & (ranks >= k - order[-1])
            chosen = values.index_select(0, order)
            if (
                ties.any()
                | (values[ranked[-1]] <= self.threshold)
                | ~values.isfinite().all()
            ):
                return None
            return torch.cat(
                (
                    boxes.new_zeros((self.top_n, 1)),
                    boxes[order],
                    chosen[:, None],
                    labels[order, None].to(boxes),
                ),
                1,
            )
        return None

    def _predict_prefix(self, rois, scores, location, info):
        op = _grouped_nms(scores)
        if op is not None and 0 <= self.nms["nms_iou_thresh"] <= 1:
            return self._batched_prefix(rois, scores, location, info, op)
        # With strictly ordered scores, lower-ranked boxes cannot suppress any
        # of this prefix. If too few survive we must decode the full set.
        k = self.pre_nms_candidates
        foreground = scores[:, 1:]
        if foreground.numel() <= k:
            return None
        values, indices = foreground.flatten().topk(k + 1, sorted=True)
        if (
            (values[:-1] == values[1:]).any()
            | (values[k - 1] <= 0)
            | ~values.isfinite().all()
        ):
            return None

        indices = indices[:k]
        labels = indices % foreground.shape[1] + 1
        rows = indices // foreground.shape[1]
        offsets = location.reshape(len(rois), -1, 4)[rows, labels]
        boxes = offset2bbox(rois[rows, 1:5], offsets, **self.bbox_normalize)
        boxes = clip_bbox(boxes, info)
        # Preserve rank within each class and never translate FP32 coordinates.
        sizes = Counter(labels.cpu().tolist())
        order = (labels * k + torch.arange(k, device=labels.device)).argsort()
        dets = torch.cat((boxes, values[:k, None]), 1)[order].contiguous()
        sorted_labels = labels[order].to(dets)
        groups = []
        start = 0
        for cls, count in sorted(sizes.items()):
            group = dets[start : start + count]
            if count == 1:
                label = sorted_labels[start : start + 1, None]
            else:
                group, _ = nms(group, self.nms)
                label = group.new_full((len(group), 1), cls)
            groups.append(torch.cat((group, label), 1))
            start += count
        kept = torch.cat(groups)
        if len(kept) < self.top_n:
            return None
        kept = kept[kept[:, 4].topk(self.top_n).indices]
        return torch.cat((kept.new_zeros((len(kept), 1)), kept), 1)

    @torch.no_grad()
    def predict(self, rois, predictions, image_info, start_index):
        if rois.shape[0] == 0:
            return {"dt_bboxes": rois.new_zeros((1, 7))}
        class_scores, location = predictions
        if (
            start_index == 0
            and 0 < self.top_n <= self.pre_nms_candidates
            and not self.share_location
            and self.threshold >= 0
            and self.nms["type"] == "naive"
            and 0 <= self.nms["nms_iou_thresh"] <= 1
            and location.shape[1] == 4 * class_scores.shape[1]
        ):
            op = _grouped_nms(class_scores)
            if op is not None:
                return self._predict_images(
                    rois, class_scores, location, image_info, start_index, op
                )
        if (
            0 < self.top_n <= self.pre_nms_candidates
            and len(image_info) == 1
            and start_index == 1
            and not self.share_location
            and self.threshold == 0
            and self.nms["type"] == "naive"
            and location.shape[1] == 4 * class_scores.shape[1]
        ):
            result = self._predict_prefix(rois, class_scores, location, image_info[0])
            if result is not None:
                return {"dt_bboxes": result}
        return self._predict_images(
            rois, class_scores, location, image_info, start_index
        )

    def _predict_images(
        self, rois, class_scores, location, image_info, start_index, op=None
    ):
        results = []
        boxes = None
        for image, info in enumerate(image_info):
            image_mask = rois[:, 0].long() == image
            if op is not None:
                rows = torch.nonzero(image_mask).flatten()
                if rows.numel() == 0:
                    continue
                prefix = self._batched_prefix(
                    rois[rows],
                    class_scores[rows],
                    location[rows],
                    info,
                    op,
                    start_index,
                )
                if prefix is not None:
                    prefix[:, 0] = image
                    results.append(prefix)
                    continue
            if boxes is None:
                boxes = offset2bbox(rois[:, 1:5], location, **self.bbox_normalize)
                boxes = boxes.view(len(rois), -1, 4)
                if self.share_location:
                    boxes = boxes.expand(-1, class_scores.shape[1], -1)
            image_boxes, image_scores = boxes[image_mask], class_scores[image_mask]
            detections = []
            for cls in range(start_index, class_scores.shape[1]):
                scores = image_scores[:, cls]
                keep = scores > self.threshold
                if not keep.any():
                    continue
                class_boxes = image_boxes[keep, cls].clone()
                class_boxes = clip_bbox(class_boxes, image_info[image])
                dets, _ = nms(
                    torch.cat((class_boxes, scores[keep, None]), 1),
                    self.nms,
                    descending=False,
                )
                label = dets.new_full((len(dets), 1), cls + 1 - start_index)
                batch = dets.new_full((len(dets), 1), image)
                detections.append(torch.cat((batch, dets, label), 1))
            if detections:
                merged = torch.cat(detections)
                if self.top_n >= 0 and len(merged) > self.top_n:
                    merged = merged[merged[:, 5].argsort(descending=True)[: self.top_n]]
                results.append(merged)
        if not results:
            output = rois.new_zeros((1, 7))
        else:
            output = torch.cat(results)
        return {"dt_bboxes": output}
