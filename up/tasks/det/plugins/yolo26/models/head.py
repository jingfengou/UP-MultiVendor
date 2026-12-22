"""YOLO26 end-to-end detection and classification heads."""

import math
from copy import deepcopy

import torch
from torch import nn

from .blocks import Conv, DWConv


def make_anchors(features, strides):
    centers, scales = [], []
    for feature, stride in zip(features, strides):
        height, width = feature.shape[-2:]
        options = {"device": feature.device, "dtype": feature.dtype}
        y, x = torch.meshgrid(
            torch.arange(height, **options) + 0.5,
            torch.arange(width, **options) + 0.5,
            indexing="ij",
        )
        centers.append(torch.stack((x, y), dim=-1).reshape(-1, 2))
        scales.append(torch.full((height * width, 1), stride, **options))
    return torch.cat(centers), torch.cat(scales)


class Detect(nn.Module):
    def __init__(self, classes, channels):
        super().__init__()
        self.nc, self.nl, self.reg_max = classes, len(channels), 1
        self.no = classes + 4
        self.end2end, self.export, self.dynamic = True, False, False
        self.max_det = 300
        self.stride = torch.zeros(self.nl)
        self.anchors, self.strides = torch.empty(0), torch.empty(0)
        self.shape = None
        box_channels = max(16, channels[0] // 4)
        class_channels = max(channels[0], min(classes, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(c, box_channels, 3),
                Conv(box_channels, box_channels, 3),
                nn.Conv2d(box_channels, 4, 1),
            )
            for c in channels
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(c, c, 3), Conv(c, class_channels)),
                nn.Sequential(
                    DWConv(class_channels, class_channels, 3),
                    Conv(class_channels, class_channels),
                ),
                nn.Conv2d(class_channels, classes, 1),
            )
            for c in channels
        )
        self.dfl = nn.Identity()
        self.one2one_cv2 = deepcopy(self.cv2)
        self.one2one_cv3 = deepcopy(self.cv3)

    @property
    def one2many(self):
        return {"box_head": self.cv2, "cls_head": self.cv3}

    @property
    def one2one(self):
        return {"box_head": self.one2one_cv2, "cls_head": self.one2one_cv3}

    def _predict(self, features, box_head, cls_head):
        batch = features[0].shape[0]
        boxes = [layer(x).view(batch, 4, -1) for layer, x in zip(box_head, features)]
        scores = [
            layer(x).view(batch, self.nc, -1) for layer, x in zip(cls_head, features)
        ]
        return {
            "boxes": torch.cat(boxes, dim=-1),
            "scores": torch.cat(scores, dim=-1),
            "feats": features,
        }

    def forward(self, features):
        detached = [x.detach() for x in features]
        if not self.training and self.export:
            return self.decode(self._predict(detached, **self.one2one))
        predictions = {
            "one2many": self._predict(features, **self.one2many),
            "one2one": self._predict(detached, **self.one2one),
        }
        if self.training:
            return predictions
        return self.decode(predictions["one2one"]), predictions

    def decode(self, predictions):
        features = predictions["feats"]
        if self.dynamic or self.shape != features[0].shape:
            self.anchors, self.strides = (
                tensor.transpose(0, 1) for tensor in make_anchors(features, self.stride)
            )
            self.shape = features[0].shape
        left_top, right_bottom = predictions["boxes"].chunk(2, dim=1)
        boxes = (
            torch.cat(
                (
                    self.anchors.unsqueeze(0) - left_top,
                    self.anchors.unsqueeze(0) + right_bottom,
                ),
                dim=1,
            )
            * self.strides
        )
        scores = predictions["scores"].sigmoid().transpose(1, 2)
        boxes = boxes.transpose(1, 2)
        count = min(self.max_det, scores.shape[1])
        indices = scores.amax(dim=-1).topk(count)[1].unsqueeze(-1)
        candidates = scores.gather(1, indices.expand(-1, -1, self.nc))
        values, classes = candidates.flatten(1).topk(count)
        indices = indices.gather(1, (classes // self.nc).unsqueeze(-1))
        boxes = boxes.gather(1, indices.expand(-1, -1, 4))
        return torch.cat(
            (boxes, values.unsqueeze(-1), (classes % self.nc).unsqueeze(-1).float()), -1
        )

    @torch.no_grad()
    def bias_init(self):
        for branch in (self.one2many, self.one2one):
            for index, (box, cls) in enumerate(
                zip(branch["box_head"], branch["cls_head"])
            ):
                box[-1].bias.fill_(2.0)
                cls[-1].bias[: self.nc] = math.log(
                    5 / self.nc / (640 / self.stride[index]) ** 2
                )


class Classify(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.conv = Conv(channels, 1280)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(1280, classes)
        self.export = False

    def forward(self, x):
        logits = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        if self.training:
            return logits
        probabilities = logits.softmax(1)
        return probabilities if self.export else (probabilities, logits)
