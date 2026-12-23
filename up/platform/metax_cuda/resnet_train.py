"""FP32 ResNet-50 training on C500. Keep native convolutions and batch statistics."""

import torch
from torch import nn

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
                stage[i] = _TrainingBlock(block)
