"""FP32 ResNet-50 training on C500. Keep native convolutions and batch statistics."""

import torch
from torch import nn
from torch.nn import functional as F

from up.models.backbones.resnet import Bottleneck, ResNet

from . import _fusion


class _AddReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, shortcut):
        y = _fusion.residual_relu(path, shortcut)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        grad = torch.ops.aten.threshold_backward(dy, y, 0)
        return grad, grad


class _StrideTwo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return F.conv2d(x, weight, stride=2, padding=weight.size(2) // 2)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        pad = weight.size(2) // 2
        # Retain the vendor dW reduction. Higher derivatives use native autograd.
        native = torch.is_grad_enabled()
        dx, dw, _ = torch.ops.aten.convolution_backward(
            dy,
            x,
            weight,
            None,
            [2, 2],
            [pad, pad],
            [1, 1],
            False,
            [0, 0],
            1,
            [native, True, False],
        )
        if not native:
            dx = _fusion.stride2_dx(x, weight, dy)
        return dx, dw


def _training_input(x):
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and not torch.jit.is_tracing()
        and not torch.backends.cudnn.allow_tf32
        and 0 < x.numel() < 2**31
    )


class _DownsampleConv(nn.Conv2d):
    def __init__(self, conv):
        super().__init__(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=2,
            padding=conv.padding,
            bias=False,
            device="meta",
        )
        self.weight = conv.weight
        self.training = conv.training

    def forward(self, x):
        if (
            self.training
            and _training_input(x)
            and x.requires_grad
            and self.weight.requires_grad
            and x.is_contiguous(memory_format=torch.channels_last)
            and x.size(0) in (36, 64)
            and x.size(2) == x.size(3)
            and x.size(2) in (56, 28, 14)
        ):
            return _StrideTwo.apply(x, self.weight)
        return super().forward(x)


class _TrainingBlock(Bottleneck):
    def __init__(self, block):
        nn.Module.__init__(self)
        for name, module in block.named_children():
            self.add_module(name, module)
        self.norm1_name, self.norm2_name = block.norm1_name, block.norm2_name
        self.norm3_name = block.norm3_name
        self.drop_path = None
        self.stride = block.stride
        self.downsample = block.downsample
        self.training = block.training

    def forward(self, x):
        if not self.training or not _training_input(x):
            return super().forward(x)
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.relu(self.norm2(self.conv2(y)))
        y = self.norm3(self.conv3(y))
        skip = self.downsample(x) if self.downsample is not None else x
        if (
            y.stride() == skip.stride()
            and y.is_contiguous(memory_format=torch.channels_last)
            and y.numel() % 4 == 0
            and y.storage_offset() % 4 == skip.storage_offset() % 4 == 0
            and 0 < y.numel() < 2**31
        ):
            return _AddReLU.apply(y, skip)
        return self.relu(y.add_(skip))


def _can_split(conv):
    return (
        type(conv) is nn.Conv2d
        and conv.bias is None
        and conv.groups == 1
        and conv.dilation == (1, 1)
        and conv.stride == (2, 2)
        and conv.padding_mode == "zeros"
        and (conv.kernel_size, conv.padding) in (((1, 1), (0, 0)), ((3, 3), (1, 1)))
        and conv.in_channels % 4 == 0
    )


def optimize_resnet_training(model):
    for net in model.modules():
        if type(net) is not ResNet or net.frozen_layers:
            continue
        stages = (net.layer1, net.layer2, net.layer3, net.layer4)
        if [len(s) if s is not None else 0 for s in stages] != [3, 4, 6, 3]:
            continue
        for stage in stages:
            for i, block in enumerate(stage):
                if type(block) is not Bottleneck or block.drop_path is not None:
                    continue
                if _can_split(block.conv2):
                    block.conv2 = _DownsampleConv(block.conv2)
                skip = block.downsample
                if type(skip) is nn.Sequential and len(skip) and _can_split(skip[0]):
                    skip[0] = _DownsampleConv(skip[0])
                stage[i] = _TrainingBlock(block)
