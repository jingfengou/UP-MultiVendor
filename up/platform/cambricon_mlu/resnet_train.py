"""CNNL training for the FP32 ImageNet ResNet-50 recipe on MLU590."""

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck, ResNet
from up.tasks.cls.models.heads.cls_head import BaseClsHead
from up.tasks.cls.models.postprocess.cls_postprocess import BaseClsPostProcess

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


class _ForkReLU(torch.autograd.Function):
    """Pass the same activation to both paths, keeping their gradients separate."""

    @staticmethod
    def forward(ctx, path, skip):
        y = _resnet.residual_relu(path, skip)
        ctx.save_for_backward(y)
        return y, y.view_as(y)

    @staticmethod
    def backward(ctx, path, skip):
        (y,) = ctx.saved_tensors
        if not torch.is_grad_enabled() and all(
            z.is_contiguous(memory_format=torch.channels_last) for z in (path, skip)
        ):
            dy = _resnet.residual_relu(path, skip, y)
        else:
            dy = torch.ops.aten.threshold_backward(path + skip, y, 0)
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


def _no_hooks(module):
    return not (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _eligible(block):
    return (
        type(block) is Bottleneck
        and block.training
        and block.drop_path is None
        and _no_hooks(block)
        and type(block.relu) is nn.ReLU
        and _no_hooks(block.relu)
        and all(
            type(bn) is nn.BatchNorm2d
            and bn.training
            and bn.affine
            and bn.track_running_stats
            and bn.momentum is not None
            and bn.weight.dtype == torch.float32
            and _no_hooks(bn)
            for bn in (block.norm1, block.norm2, block.norm3)
        )
    )


class _TrainingStage(nn.Sequential):
    """Retain ordinary bottlenecks for evaluation, hooks and individual block calls."""

    def forward(self, x):
        if (
            not self.training
            or x.device.type != "mlu"
            or x.dtype != torch.float32
            or x.size(0) < 2
            or torch.is_autocast_enabled("mlu")
            or torch.jit.is_tracing()
            or not all(map(_eligible, self))
        ):
            return super().forward(x)
        skip = x
        for i, block in enumerate(self):
            y = _activate(block.conv1(x), block.norm1)
            y = _activate(block.conv2(y), block.norm2)
            y = block.norm3(block.conv3(y))
            if block.downsample is not None:
                skip = block.downsample(skip)
            if (
                y.shape != skip.shape
                or not y.is_contiguous(memory_format=torch.channels_last)
                or not skip.is_contiguous(memory_format=torch.channels_last)
                or not 0 < y.numel() < 2**31 - 16385
            ):
                x = skip = block.relu(y.add_(skip))
            elif i + 1 == len(self):
                x = _ResidualReLU.apply(y, skip)
            else:
                x, skip = _ForkReLU.apply(y, skip)
        return x


class _TrainingTop1(BaseClsPostProcess):
    """Keep the count on the device so nonzero() cannot stall the backward pass."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.prefix = source.prefix
        self.cls_loss = source.cls_loss
        self.multilabel = source.multilabel

    def get_acc(self, logits, targets):
        if (
            logits.device.type != "mlu"
            or logits.ndim != 2
            or logits.dtype != torch.float32
            or targets.shape != logits.shape[:1]
            or not targets.numel()
        ):
            return super().get_acc(logits, targets)
        valid = targets.ne(-1)
        match = logits.topk(1, dim=1).indices.flatten().eq(targets)
        hits = (match & valid).float().sum().reshape(1)
        count = valid.float().sum().clamp_min_(1)
        return hits.mul_(torch.full_like(count, 100.0) / count)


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
            type(stage) is nn.Sequential
            and _no_hooks(stage)
            and all(map(_eligible, stage))
            for stage in stages
        ):
            continue
        net.to(memory_format=torch.channels_last)
        for i, stage in enumerate(stages, 1):
            setattr(net, f"layer{i}", _TrainingStage(*stage))
        post = getattr(model, "post_process", None)
        if (
            type(post) is BaseClsPostProcess
            and post.training
            and not post.multilabel
            and _no_hooks(post)
        ):
            model.post_process = _TrainingTop1(post)
