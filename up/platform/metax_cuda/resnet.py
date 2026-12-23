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


def _pointwise(conv, x, step=1):
    pixels = x.permute(0, 2, 3, 1)[:, ::step, ::step].contiguous()
    return F.linear(pixels, conv.weight.flatten(1), conv.bias).permute(0, 3, 1, 2)


class _ImageNetBlock(FoldedBottleneck):
    """C500 FP32, 224-pixel ImageNet batches. Keep other shapes on the folded path."""

    def __init__(self, block):
        super().__init__(block)
        self.step = block.conv2.stride[0]
        self.width = block.conv2.in_channels
        self.spatial = (3584 // self.width) * self.step
        if self.width == 512:
            # A contiguous (K, N) right operand selects the same accumulation
            # order as the folded 7x7-stage convolution. Keep the OIHW shape.
            w = self.conv2.weight
            packed = w.detach().permute(2, 3, 1, 0).contiguous()
            self.conv2.weight = nn.Parameter(
                packed.permute(3, 2, 0, 1), w.requires_grad
            )

    def forward(self, x):
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or not x.is_cuda
            or x.dtype != torch.float32
            or x.size(0) != 8
            or x.shape[2:] != (self.spatial, self.spatial)
            or not x.is_contiguous(memory_format=torch.channels_last)
            or x.storage_offset() % 4
            or torch.jit.is_tracing()
        ):
            return super().forward(x)
        from . import _fusion

        y = _pointwise(self.conv1, x).relu_()
        if self.width == 64:
            y = self.conv2(y)
        else:
            pixels = _fusion.patches3x3(y, self.step)
            weight = self.conv2.weight.permute(0, 2, 3, 1).flatten(1)
            if self.width == 512:
                scores = (pixels @ weight.t().contiguous()).add_(self.conv2.bias)
            else:
                scores = F.linear(pixels, weight, self.conv2.bias)
            y = scores.relu_().permute(0, 3, 1, 2)
        skip = (
            x
            if self.downsample is None
            else _pointwise(self.downsample[0], x, self.step)
        )
        return _fusion.residual_relu(_pointwise(self.conv3, y), skip)


def _standard_block(block):
    conv = block.conv2
    if not (
        conv.kernel_size == (3, 3)
        and conv.dilation == conv.padding == (1, 1)
        and conv.stride in ((1, 1), (2, 2))
        and conv.groups == 1
        and conv.in_channels == conv.out_channels
        and conv.in_channels in (64, 128, 256, 512)
    ):
        return False
    for projection in (block.conv1, block.conv3):
        if type(projection) is nn.Conv2d and not (
            projection.kernel_size == projection.stride == (1, 1)
            and projection.groups == 1
            and projection.padding == (0, 0)
        ):
            return False
    skip = block.downsample
    if skip is None:
        return conv.stride == (1, 1)
    return (
        type(skip) is nn.Sequential
        and len(skip) == 2
        and type(skip[1]) is nn.Identity
        and type(skip[0]) is nn.Conv2d
        and skip[0].bias is not None
        and skip[0].stride == conv.stride
        and skip[0].groups == 1
        and skip[0].kernel_size == (1, 1)
        and skip[0].padding == (0, 0)
    )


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
    stages = (module.layer1, module.layer2, module.layer3, module.layer4)
    resnet50 = [len(s) if s is not None else 0 for s in stages] == [3, 4, 6, 3]
    for stage in stages:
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
                cls = (
                    _ImageNetBlock
                    if resnet50 and _standard_block(block)
                    else FoldedBottleneck
                )
                stage[index] = cls(block).eval()
