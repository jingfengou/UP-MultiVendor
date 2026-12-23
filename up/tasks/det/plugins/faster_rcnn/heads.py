"""RPN and two-FC RoI components using the original UP dictionary interface."""

import math

import torch
from torch import nn

from up.extensions import build_generic_roipool
from up.tasks.det.models.utils.assigner import map_rois_to_level
from up.tasks.det.models.utils.pyramid import pyramid_conv
from up.utils.general.registry_factory import (
    MODULE_PROCESS_REGISTRY,
    MODULE_ZOO_REGISTRY,
)
from up.utils.model.initializer import init_weights_normal, initialize_from_cfg

from .supervisors import build_bbox_supervisor


@MODULE_ZOO_REGISTRY.register("NaiveRPN")
class NaiveRPN(nn.Module):
    def __init__(
        self,
        inplanes,
        feat_planes=256,
        num_classes=2,
        num_anchors=3,
        class_activation="sigmoid",
        num_level=5,
        initializer=None,
        init_prior=None,
    ):
        super().__init__()
        if num_classes != 2 or class_activation not in ("sigmoid", "softmax"):
            raise ValueError("RPN predicts foreground/background")
        self.num_level, self.num_anchors = num_level, num_anchors
        channels = 1 if class_activation == "sigmoid" else 2
        self.conv3x3 = nn.Conv2d(inplanes, feat_planes, 3, padding=1)
        self.relu3x3 = nn.ReLU(inplace=True)
        self.conv_cls = nn.Conv2d(feat_planes, num_anchors * channels, 1)
        self.conv_loc = nn.Conv2d(feat_planes, num_anchors * 4, 1)
        initialize_from_cfg(self, initializer)
        if init_prior is not None:
            nn.init.constant_(
                self.conv_cls.bias, -math.log((1 - init_prior) / init_prior)
            )

    def forward(self, input):
        predictions = []
        for feature in input["features"][: self.num_level]:
            feature = self.relu3x3(pyramid_conv(self.conv3x3, feature))
            cls = self.conv_cls(feature).float()
            loc = self.conv_loc(feature).float()
            predictions.append((cls, loc))
        return {"preds": predictions, "rpn_preds": predictions}


@MODULE_PROCESS_REGISTRY.register("BboxFC_Pre")
class BboxFCPre(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.supervisor = build_bbox_supervisor(cfg["bbox_supervisor"])
        self.roipool = build_generic_roipool(cfg["roipooling"])
        self.levels = tuple(cfg["fpn"]["fpn_levels"])
        self.base_scale = cfg["fpn"].get("base_scale", 56)
        if not self.levels:
            raise ValueError("BboxFC_Pre requires at least one FPN level")

    def forward(self, input):
        result = {}
        if self.training:
            record, rois, labels, boxes, weight = self.supervisor.get_targets(input)
            result.update(
                sample_record=record,
                cls_target=labels,
                loc_target=boxes,
                loc_weight=weight,
            )
        else:
            rois = input["dt_bboxes"][:, :5]
        level_rois, recover_inds = map_rois_to_level(self.levels, self.base_scale, rois)
        pooled = []
        for level, selected in zip(self.levels, level_rois):
            if selected.numel() == 0:
                continue
            pooled.append(
                self.roipool(
                    selected, input["features"][level], int(input["strides"][level])
                )
            )
        if pooled:
            pooled_feats = torch.cat(pooled, dim=0)
        else:
            feature = input["features"][self.levels[0]]
            size = self.roipool.pooled_h
            pooled_feats = feature.new_empty((0, feature.shape[1], size, size))
        result.update(
            pooled_feats=pooled_feats,
            rois=torch.cat(level_rois, dim=0),
            recover_inds=recover_inds,
        )
        return result


@MODULE_ZOO_REGISTRY.register("BboxFC")
class BboxFC(nn.Module):
    def __init__(self, inplanes, feat_planes, num_classes, cfg, initializer=None):
        super().__init__()
        self.class_activation = cfg.get("class_activation", "softmax")
        # UP counts the background class in num_classes for both activations.
        channels = num_classes + {"softmax": 0, "sigmoid": -1}[self.class_activation]
        size = cfg["roipooling"]["pool_size"]
        self.fc6 = nn.Linear(inplanes * size * size, feat_planes)
        self.fc7 = nn.Linear(feat_planes, feat_planes)
        self.fc_rcnn_cls = nn.Linear(feat_planes, channels)
        self.fc_rcnn_loc = nn.Linear(
            feat_planes, 4 if cfg.get("share_location") else channels * 4
        )
        self.relu = nn.ReLU(inplace=True)
        initialize_from_cfg(self, initializer)
        init_weights_normal(self.fc_rcnn_cls, 0.01)
        init_weights_normal(self.fc_rcnn_loc, 0.001)

    def forward(self, input):
        feature = self.relu(self.fc6(input["pooled_feats"].flatten(1)))
        feature = self.relu(self.fc7(feature))
        predictions = (
            self.fc_rcnn_cls(feature).float(),
            self.fc_rcnn_loc(feature).float(),
        )
        return {"bbox_preds": predictions, "deploy_output_node": predictions}
