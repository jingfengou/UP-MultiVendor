"""UP adapter for the one-stage Deformable DETR-R50 COCO recipe."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from up.utils.env.dist_helper import env
from up.utils.general.hook_helper import Hook
from up.utils.general.registry_factory import HOOK_REGISTRY, MODULE_ZOO_REGISTRY

from ..deformable.deformable_transformer import DeformableTransformer
from ..deformable.detector import DeformableDETR, PostProcess
from ..deformable.matcher import HungarianMatcher
from ..deformable.position import PositionEmbeddingSine
from ..official.backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from ..official.detr import SetCriterion
from .detr import OfficialDetr
from .pap import PAPCriterion


@HOOK_REGISTRY.register("detr_accumulate")
class DetrAccumulate(Hook):
    """Keep local ranking pools intact when fewer devices are available."""

    def before_train(self):
        runner = self.runner_ref()
        self.steps = runner.data_loaders["train"].accumulate
        if self.steps > 1 and runner.execution.get("zero_grad_before_backward"):
            raise ValueError("Accumulation needs zero_grad after optimizer steps")
        runner.lr_scheduler.accumulate = self.steps

    def after_forward(self, cur_iter, output):
        if self.steps > 1:
            output["model.loss"].register_hook(lambda grad: grad / self.steps)


class FocalCriterion(SetCriterion):
    """Deformable DETR uses sigmoid focal scores without a background logit."""

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        logits = outputs["pred_logits"]
        batch, query = self._get_src_permutation_idx(indices)
        classes = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
        labels = torch.zeros_like(logits)
        labels[batch.to(logits.device), query.to(logits.device), classes] = 1
        prob = logits.sigmoid()
        error = labels * (1 - prob) + (1 - labels) * prob
        alpha = 0.25 * labels + 0.75 * (1 - labels)
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return {"loss_ce": (alpha * error.square() * bce).sum() / num_boxes}


@MODULE_ZOO_REGISTRY.register("deformable_detr_r50")
class DeformableDetrR50(OfficialDetr):
    def __init__(self, loss=None, num_feature_levels=4, pretrained=True):
        nn.Module.__init__(self)
        if num_feature_levels not in (1, 4):
            raise ValueError("Use one level for search or four for training")
        weights = (
            ResNet50_Weights.IMAGENET1K_V1 if pretrained and env.is_master() else None
        )
        body = resnet50(weights=weights, norm_layer=FrozenBatchNorm2d)
        multi = num_feature_levels == 4
        channels = [512, 1024, 2048] if multi else [2048]
        backbone = BackboneBase(body, True, channels, return_interm_layers=multi)
        if multi:
            backbone.body.return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
        joined = Joiner(backbone, PositionEmbeddingSine(128, normalize=True))
        joined.num_channels = channels
        joined.strides = [8, 16, 32] if multi else [32]
        transformer = DeformableTransformer(
            dim_feedforward=1024,
            return_intermediate_dec=True,
            num_feature_levels=num_feature_levels,
        )
        self.detector = DeformableDETR(
            joined,
            transformer,
            num_classes=91,
            num_queries=300,
            num_feature_levels=num_feature_levels,
            aux_loss=True,
        )
        matcher = HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2)
        layers = transformer.decoder.num_layers
        if loss is not None:
            self.criterion = PAPCriterion(matcher, loss, layers)
        else:
            weights = {"loss_ce": 2, "loss_bbox": 5, "loss_giou": 2}
            aux = {f"{k}_{i}": v for i in range(layers - 1) for k, v in weights.items()}
            self.criterion = FocalCriterion(
                91, matcher, {**weights, **aux}, 0.1, ["labels", "boxes"]
            )
        self.postprocessors = {"bbox": PostProcess()}
        self.deploy = False
