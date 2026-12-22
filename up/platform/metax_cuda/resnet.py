"""FP32 ResNet inference on MetaX."""

import torch
from torch import nn
from torch.nn import functional as F

from up.models.backbones.resnet import Bottleneck, ResNet


class PointwiseLinear(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, image):
        pixels = image.permute(0, 2, 3, 1).contiguous()
        scores = F.linear(pixels, self.weight.flatten(1), self.bias)
        return scores.permute(0, 3, 1, 2)


def optimize_resnet(module):
    if (
        type(module) is not ResNet
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32
    ):
        return
    # At these spatial sizes, MACA's FP32 GEMM is faster for pointwise convolutions.
    for layer in (module.layer3, module.layer4):
        if layer is None:
            continue
        for block in layer:
            if type(block) is not Bottleneck:
                continue
            for name in ("conv1", "conv3"):
                conv = getattr(block, name)
                if (
                    type(conv) is nn.Conv2d
                    and conv.weight.dtype == torch.float32
                    and conv.kernel_size == (1, 1)
                    and conv.stride == (1, 1)
                    and conv.padding == (0, 0)
                    and conv.groups == 1
                ):
                    setattr(block, name, PointwiseLinear(conv).eval())
