"""UP-registered Faster R-CNN proposal and detection post-processing."""

import copy

import torch
from torch import nn

from up.extensions import nms
from up.models.losses import build_loss
from up.tasks.det.models.postprocess.roi_predictor import (
    build_roi_predictor,
)
from up.tasks.det.models.postprocess.roi_supervisor import build_roi_supervisor
from up.tasks.det.models.utils.anchor_generator import build_anchor_generator
from up.tasks.det.models.utils.bbox_helper import (
    clip_bbox,
    offset2bbox,
)
from up.utils.general.registry_factory import (
    BBOX_PREDICTOR_REGISTRY,
    MODULE_PROCESS_REGISTRY,
)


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

    def forward(self, input):
        predictions, shapes = self._flatten(input["preds"], input["strides"])
        anchors = self.anchor_generator.get_anchors(
            shapes, device=predictions[0][0].device
        )
        output = {}
        if self.training:
            targets = self._targets(anchors, input, predictions)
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
        self, bbox_normalize, bbox_score_thresh, top_n, nms, share_location=False
    ):
        self.bbox_normalize = bbox_normalize
        self.threshold = bbox_score_thresh
        self.top_n = top_n
        self.nms = nms
        self.share_location = share_location

    @torch.no_grad()
    def predict(self, rois, predictions, image_info, start_index):
        if rois.shape[0] == 0:
            return {"dt_bboxes": rois.new_zeros((1, 7))}
        class_scores, location = predictions
        boxes = offset2bbox(
            rois[:, 1:5],
            location,
            **self.bbox_normalize,
        )
        boxes = boxes.view(len(rois), -1, 4)
        if self.share_location:
            boxes = boxes.expand(-1, class_scores.shape[1], -1)
        results = []
        for image in range(len(image_info)):
            image_mask = rois[:, 0].long() == image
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
