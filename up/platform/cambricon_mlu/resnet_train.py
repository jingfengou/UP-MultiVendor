"""CNNL training for the FP32 ImageNet ResNet-50 recipe on MLU590."""

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck, ResNet
from up.tasks.cls.models.heads.cls_head import BaseClsHead

from . import _bn, _resnet


class _ResidualReLU(torch.autograd.Function):
    """Keep the original final BN reduction and fuse only the two pointwise operations."""

    @staticmethod
    def forward(ctx, x, skip):
        out = _resnet.residual_relu(x, skip)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad):
        (out,) = ctx.saved_tensors
        dy = torch.ops.aten.threshold_backward(grad, out, 0)
        return dy, dy


class _TrainBNReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps, momentum):
        x = x.contiguous(memory_format=torch.channels_last)
        y, mu, inv = _bn.train_forward(x, weight, bias, mean, var, eps, momentum)
        ctx.save_for_backward(x, y, weight, mu, inv)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad):
        x, y, weight, mu, inv = ctx.saved_tensors
        dx, dw, db = _bn.train_backward(
            x,
            y,
            grad.contiguous(memory_format=torch.channels_last),
            weight,
            mu,
            inv,
            ctx.eps,
        )
        return dx, dw, db, None, None, None, None


def _activate(x, norm):
    norm.num_batches_tracked.add_(1)
    return _TrainBNReLU.apply(
        x,
        norm.weight,
        norm.bias,
        norm.running_mean,
        norm.running_var,
        norm.eps,
        norm.momentum,
    )


def _plain_bn(norm):
    return (
        type(norm) is nn.BatchNorm2d
        and norm.training
        and norm.affine
        and norm.track_running_stats
        and norm.momentum is not None
        and norm.weight.dtype == torch.float32
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and not norm._backward_hooks
        and not norm._backward_pre_hooks
    )


class _TrainingBlock(Bottleneck):
    def __init__(self, block):
        nn.Module.__init__(self)
        for name, child in block.named_children():
            self.add_module(name, child)
        self.norm1_name = block.norm1_name
        self.norm2_name = block.norm2_name
        self.norm3_name = block.norm3_name
        self.stride = block.stride
        self.downsample = block.downsample
        self.drop_path = None
        self.training = block.training

    def forward(self, x):
        if (
            not self.training
            or x.device.type != "mlu"
            or x.dtype != torch.float32
            or x.size(0) < 2
            or torch.is_autocast_enabled("mlu")
            or self.relu._forward_hooks
            or self.relu._forward_pre_hooks
            or self.relu._backward_hooks
            or self.relu._backward_pre_hooks
            or not all(map(_plain_bn, (self.norm1, self.norm2, self.norm3)))
        ):
            return super().forward(x)
        y = _activate(self.conv1(x), self.norm1)
        y = _activate(self.conv2(y), self.norm2)
        y = self.norm3(self.conv3(y))
        skip = self.downsample(x) if self.downsample is not None else x
        if (
            y.shape == skip.shape
            and y.is_contiguous(memory_format=torch.channels_last)
            and skip.is_contiguous(memory_format=torch.channels_last)
            and 0 < y.numel() < 2**31 - 16385
        ):
            return _ResidualReLU.apply(y, skip)
        return self.relu(y.add_(skip))


def optimize_resnet_training(model):
    """Leave detection backbones, frozen norms and other depths untouched."""
    if not hasattr(_bn, "train_forward") or not any(
        type(m) is BaseClsHead for m in model.modules()
    ):
        return
    for net in model.modules():
        if type(net) is not ResNet or net.frozen_layers or list(net.out_layers) != [4]:
            continue
        stages = (net.layer1, net.layer2, net.layer3, net.layer4)
        if [len(stage) for stage in stages] != [3, 4, 6, 3]:
            continue
        if not all(
            type(block) is Bottleneck
            and block.drop_path is None
            and type(block.relu) is nn.ReLU
            and not block._forward_hooks
            and not block._forward_pre_hooks
            and not block._backward_hooks
            and not block._backward_pre_hooks
            and all(map(_plain_bn, (block.norm1, block.norm2, block.norm3)))
            for stage in stages
            for block in stage
        ):
            continue
        net.to(memory_format=torch.channels_last)
        for stage in stages:
            for index, block in enumerate(stage):
                stage[index] = _TrainingBlock(block)
