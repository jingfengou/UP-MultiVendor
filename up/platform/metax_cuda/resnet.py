"""FP32 ResNet inference on MetaX."""

from importlib.util import find_spec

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


class FoldedConvReLU(nn.Module):
    """Apply a folded convolution, its bias, an optional shortcut, then ReLU."""

    def __init__(self, conv):
        super().__init__()
        self.weight, self.bias = conv.weight, conv.bias
        self.options = conv.stride, conv.padding, conv.dilation, conv.groups
        self.register_buffer("scale", torch.ones_like(self.bias), persistent=False)

    def forward(self, image, shortcut=None):
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or not image.is_cuda
            or image.dtype != torch.float32
            or image.numel() == 0
            or torch.jit.is_tracing()
        ):
            y = F.conv2d(image, self.weight, self.bias, *self.options)
            return torch.relu(y if shortcut is None else y + shortcut)
        from . import _fusion

        y = F.conv2d(image, self.weight, None, *self.options)
        if shortcut is not None and shortcut.stride() != y.stride():
            return (y + self.bias.view(1, -1, 1, 1) + shortcut).relu_()
        return _fusion.affine_relu(y, self.scale, self.bias, shortcut, None, None)


class FoldedBottleneck(nn.Module):
    """Keep the existing fused-bias GEMMs in the last two stages."""

    def __init__(self, block):
        super().__init__()
        self.linear = type(block.conv1) is PointwiseLinear
        self.conv1 = block.conv1 if self.linear else FoldedConvReLU(block.conv1)
        self.conv2 = FoldedConvReLU(block.conv2)
        self.conv3 = block.conv3 if self.linear else FoldedConvReLU(block.conv3)
        self.downsample = block.downsample

    def forward(self, x):
        y = self.conv1(x)
        if self.linear:
            y = y.relu_()
        y = self.conv2(y)
        skip = x if self.downsample is None else self.downsample(x)
        if self.linear:
            return self.conv3(y).add_(skip).relu_()
        return self.conv3(y, skip)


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

    if find_spec(__package__ + "._fusion") is None:
        return
    for stage in (module.layer1, module.layer2, module.layer3, module.layer4):
        if stage is None:
            continue
        for index, block in enumerate(stage):
            if type(block) is not Bottleneck or block.drop_path is not None:
                continue
            if not all(
                type(norm) is nn.Identity
                for norm in (block.norm1, block.norm2, block.norm3)
            ):
                continue
            if (
                type(block.conv1) is not type(block.conv3)
                or type(block.conv2) is not nn.Conv2d
            ):
                continue
            if all(
                (
                    type(conv) is PointwiseLinear
                    or (type(conv) is nn.Conv2d and conv.padding_mode == "zeros")
                )
                and conv.bias is not None
                and conv.weight.dtype == torch.float32
                for conv in (block.conv1, block.conv2, block.conv3)
            ):
                stage[index] = FoldedBottleneck(block).eval()
