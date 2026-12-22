"""YOLO26s network topology for the detection and classification recipes."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

from .blocks import C2PSA, SPPF, C3k2, Concat, Conv
from .head import Classify, Detect


class YOLO26Network(nn.Module):
    def __init__(self, task, classes, architecture=None):
        super().__init__()
        self.task = task
        self.nc = classes
        self.yaml = dict(architecture or {"scale": "s", "channels": 3})
        self.yaml["nc"] = classes
        modules = [
            Conv(3, 32, 3, 2),
            Conv(32, 64, 3, 2),
            C3k2(64, 128, expansion=0.25),
            Conv(128, 128, 3, 2),
            C3k2(128, 256, expansion=0.25),
            Conv(256, 256, 3, 2),
            C3k2(256, 256, nested=True),
            Conv(256, 512, 3, 2),
            C3k2(512, 512, nested=True),
        ]
        if task == "detect":
            modules.extend(
                [
                    SPPF(512),
                    C2PSA(512),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    Concat(),
                    C3k2(768, 256, nested=True),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    Concat(),
                    C3k2(512, 128, nested=True),
                    Conv(128, 128, 3, 2),
                    Concat(),
                    C3k2(384, 256, nested=True),
                    Conv(256, 256, 3, 2),
                    Concat(),
                    C3k2(768, 512, nested=True, attention=True),
                    Detect(classes, (128, 256, 512)),
                ]
            )
        elif task == "classify":
            modules.extend([C2PSA(512), Classify(512, classes)])
        else:
            raise ValueError("Expected detect or classify")
        self.model = nn.Sequential(*modules)
        self.sources = {
            12: (-1, 6),
            15: (-1, 4),
            18: (-1, 13),
            21: (-1, 10),
            23: (16, 19, 22),
        }
        self.saved_layers = {4, 6, 10, 13, 16, 19, 22} if task == "detect" else set()
        self.stride = torch.tensor([1.0])
        if task == "detect":
            head = self.model[-1]
            self.model.eval()
            head.training = True
            features = self.predict(torch.zeros(1, 3, 256, 256))["one2many"]["feats"]
            head.stride = self.stride = torch.tensor(
                [256 / feat.shape[-2] for feat in features]
            )
            self.model.train()
            head.bias_init()
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eps, module.momentum = 1e-3, 0.03
                elif isinstance(module, nn.SiLU):
                    module.inplace = True

    @property
    def end2end(self):
        return self.task == "detect"

    def _apply(self, fn):
        super()._apply(fn)
        if self.end2end:
            head = self.model[-1]
            head.stride = fn(head.stride)
            head.anchors = fn(head.anchors)
            head.strides = fn(head.strides)
        return self

    def predict(self, x):
        outputs = []
        for index, module in enumerate(self.model):
            if index in self.sources:
                x = [
                    x if source == -1 else outputs[source]
                    for source in self.sources[index]
                ]
            x = module(x)
            outputs.append(x if index in self.saved_layers else None)
        return x

    def forward(self, x):
        return self.loss(x) if isinstance(x, dict) else self.predict(x)

    def init_criterion(self):
        return classification_loss

    def loss(self, batch, predictions=None):
        if predictions is None:
            predictions = self.predict(batch["img"])
        return self.criterion(predictions, batch)

    def load(self, reference):
        source = reference.float().state_dict()
        target = self.state_dict()
        compatible = {
            key: value
            for key, value in source.items()
            if key in target and value.shape == target[key].shape
        }
        self.load_state_dict(compatible, strict=False)

    def fuse_conv_bn(self):
        """Fold all inference-time convolution and BatchNorm pairs."""
        count = 0
        for module in self.modules():
            if not isinstance(module, Conv) or type(module.bn) is not nn.BatchNorm2d:
                continue
            module.conv = fuse_conv_bn_eval(module.conv, module.bn)
            module.bn = nn.Identity()
            count += 1
        return count


def classification_loss(predictions, batch):
    logits = predictions[1] if isinstance(predictions, (tuple, list)) else predictions
    loss = F.cross_entropy(logits, batch["cls"], reduction="mean")
    return loss, loss.detach()
