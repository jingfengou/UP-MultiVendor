"""PAP's ResNet50 training path. Frozen batch statistics still have trainable affine weights."""

from functools import partial

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck, ResNet
from up.utils.general.log_helper import default_logger as logger
from up.utils.model.bn_helper import FrozenBatchNorm2d

from .compiler import active_stream
from .cube_conv import build_cube
from .packed_conv import Packed, build_conv, build_stats, pack, unpack
from .packed_resnet import build_residual


class _FixedStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps):
        n, groups, h, w, _ = x.shape
        if any(
            v.device != x.device
            or v.dtype != torch.float32
            or not v.is_contiguous()
            or v.shape != (groups * 8,)
            for v in (weight, bias, mean, var)
        ):
            raise ValueError(
                "Expected one FP32 vector for each normalization parameter"
            )
        y = torch.empty_like(x)
        args = [
            active_stream(),
            *(t.data_ptr() for t in (x, y, weight, bias, mean, var)),
        ]
        shape = (n, groups * 8, h, w, eps)
        launch = build_stats()
        status = launch(*args, None, 0, *shape)
        if status > 0:
            workspace = x.new_empty((status,), dtype=torch.uint8)
            status = launch(*args, workspace.data_ptr(), status, *shape)
        if status:
            raise RuntimeError(f"CANN BNInfer failed ({status})")
        ctx.save_for_backward(x, weight, mean, var)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, mean, var = ctx.saved_tensors
        inv = (var + ctx.eps).rsqrt()
        dx = grad * (weight * inv).view(1, -1, 1, 1, 8)
        centered = x - mean.view(1, -1, 1, 1, 8)
        dw = (centered * grad).sum((0, 2, 3)).flatten() * inv
        db = grad.sum((0, 2, 3)).flatten()
        return dx, dw, db, None, None, None


def _pair(x, conv, norm):
    stride = conv.stride[0]
    if stride == 2 and conv.kernel_size == (1, 1):
        x = x[:, :, ::2, ::2, :].contiguous()
        stride = 1
    y = Packed.apply(x, conv.weight, stride, conv.padding[0])
    return _FixedStats.apply(
        y, norm.weight, norm.bias, norm.running_mean, norm.running_var, norm.eps
    )


def _stage(layer, x):
    for b in layer:
        y = torch.relu_(_pair(x, b.conv1, b.norm1))
        y = torch.relu_(_pair(y, b.conv2, b.norm2))
        skip = _pair(x, *b.downsample) if b.downsample is not None else x
        y = _pair(y, b.conv3, b.norm3)
        if y.requires_grad or skip.requires_grad:
            x = torch.relu_(y + skip)
        else:
            if skip.shape != y.shape or not skip.is_contiguous():
                raise ValueError("Unexpected PAP residual")
            x = torch.empty_like(y)
            build_residual()(
                active_stream(), y.data_ptr(), skip.data_ptr(), x.data_ptr(), x.numel()
            )
    return x


def _supported(net):
    if (
        list(net.out_layers) != [1, 2, 3, 4]
        or list(net.frozen_layers) != [0, 1]
        or any(net.segments)
    ):
        return False
    layers = (net.layer1, net.layer2, net.layer3, net.layer4)
    if tuple(map(len, layers)) != (3, 4, 6, 3):
        return False
    for layer in layers:
        for b in layer:
            if (
                type(b) is not Bottleneck
                or b.drop_path is not None
                or type(b.relu) is not nn.ReLU
            ):
                return False
            pairs = [(b.conv1, b.norm1), (b.conv2, b.norm2), (b.conv3, b.norm3)]
            if b.downsample is not None:
                if type(b.downsample) is not nn.Sequential or len(b.downsample) != 2:
                    return False
                pairs.append(tuple(b.downsample))
            for conv, norm in pairs:
                if (
                    type(conv) is not nn.Conv2d
                    or conv.bias is not None
                    or conv.groups != 1
                    or conv.dilation != (1, 1)
                    or conv.padding_mode != "zeros"
                    or conv.kernel_size not in ((1, 1), (3, 3))
                    or conv.stride not in ((1, 1), (2, 2))
                    or conv.padding != (conv.kernel_size[0] // 2,) * 2
                    or conv.in_channels % 16
                    or conv.out_channels % 32
                    or type(norm) is not FrozenBatchNorm2d
                    or norm.training
                    or not norm.affine
                    or not norm.track_running_stats
                ):
                    return False
    return True


def _features(net, input):
    image = input["image"]
    if (
        not net.training
        or not torch.is_grad_enabled()
        or image.device.type != "npu"
        or image.shape != (16, 3, 512, 512)
        or image.dtype != torch.float32
        or torch.is_autocast_enabled("npu")
        or torch.npu.conv.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
    ):
        return ResNet.forward(net, input)
    import torch_npu

    if torch_npu.get_npu_format(image) not in (0, 2):
        return ResNet.forward(net, input)
    try:
        with torch.npu.device(image.device):
            x = pack(net.layer0(image))
            outputs = []
            for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
                x = _stage(stage, x)
                outputs.append(unpack(x))
            return {"features": outputs, "strides": net.get_outstrides()}
    except (ValueError, RuntimeError) as exc:
        net.forward = partial(ResNet.forward, net)
        logger.warning("Using standard PAP backbone after CANN error: %s", exc)
        return ResNet.forward(net, input)


def optimize_pap_backbone(model):
    for net in model.modules():
        if type(net) is not ResNet or not _supported(net):
            continue
        if any(
            build() is None
            for build in (build_conv, build_cube, build_stats, build_residual)
        ):
            return
        net.forward = partial(_features, net)
