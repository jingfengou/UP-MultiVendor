"""DETR's C8 training path. Keep frozen affine transforms after each convolution."""

from collections import OrderedDict
from functools import partial

import torch
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter

from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.utils.general.log_helper import default_logger as logger

from .cube_conv import build_cube
from .detr_projection import Projection, build_gradient
from .detr_stem import stem
from .packed_affine import affine, build_affine
from .packed_conv import build_conv, pack, unpack
from .subsample import subsample_packed


class _Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff, skip, projection):
        # A downsample is affine only. The main branch adds its skip before ReLU.
        mode = 4 if projection else int(skip is not None)
        result, mask = affine(x, coeff, skip, mode)
        ctx.save_for_backward(mask, coeff)
        ctx.backward_mode = 5 if projection else mode + 2
        return result

    @staticmethod
    def backward(ctx, grad):
        mask, coeff = ctx.saved_tensors
        dx, ds = affine(grad.contiguous(), coeff, mask, ctx.backward_mode)
        return dx, None, ds, None


class _Fork(torch.autograd.Function):
    """Add the two incoming gradients before applying the ReLU gate and scale."""

    @staticmethod
    def forward(ctx, x, coeff, skip):
        output, mask = affine(x, coeff, skip, 1)
        ctx.save_for_backward(mask, coeff)
        return output, output.view_as(output)

    @staticmethod
    def backward(ctx, grad, residual):
        mask, coeff = ctx.saved_tensors
        dx, ds = affine(grad.contiguous(), coeff, mask, 3, residual.contiguous())
        return dx, None, ds


def _point(x, conv):
    if conv.stride == (2, 2):
        x = subsample_packed(x)
    return Projection.apply(x, conv.weight)


def _features(body, coefficients, image):
    fallback = partial(IntermediateLayerGetter.forward, body)
    if (
        not body.training
        or not torch.is_grad_enabled()
        or image.device.type != "npu"
        or image.dtype != torch.float32
        or image.ndim != 4
        or image.shape[1] != 3
        or not 0 < len(image) <= 8
        # Avoid a one-pixel last stage, where CANN changes its reduction order.
        or min(image.shape[2:]) < 64
        or max(image.shape[2:]) > 1536
        or torch.is_autocast_enabled("npu")
        or not torch.npu.conv.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
    ):
        return fallback(image)
    import torch_npu

    if torch_npu.get_npu_format(image) not in (0, 2):
        return fallback(image)
    try:
        with torch.npu.device(image.device):
            x = pack(stem(body, image, coefficients))
            branch = x
            last = body.layer4[-1]
            for layer in (body.layer1, body.layer2, body.layer3, body.layer4):
                for b in layer:
                    y = _Affine.apply(
                        _point(x, b.conv1), coefficients(b.bn1), None, False
                    )
                    if b.conv2.stride == (1, 1):
                        y = Projection.apply(y, b.conv2.weight)
                    else:
                        # Strided spatial filters use CANN's native input gradient.
                        y = pack(b.conv2(unpack(y)))
                    y = _Affine.apply(y, coefficients(b.bn2), None, False)
                    skip = branch
                    if b.downsample is not None:
                        conv, norm = b.downsample
                        skip = _Affine.apply(
                            _point(skip, conv), coefficients(norm), None, True
                        )
                    y = _point(y, b.conv3)
                    if b is last:
                        x = _Affine.apply(y, coefficients(b.bn3), skip, False)
                    else:
                        x, branch = _Fork.apply(y, coefficients(b.bn3), skip)
            return OrderedDict([("0", unpack(x))])
    except (ValueError, RuntimeError) as exc:
        body.forward = fallback
        logger.warning("Using standard DETR backbone after projection error: %s", exc)
        return fallback(image)


def optimize_backbone(body, block_type, coefficients):
    if (
        type(body) is not IntermediateLayerGetter
        or body.return_layers != {"layer4": "0"}
        or tuple(body.keys())
        != ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
        or not torch.npu.conv.allow_hf32
    ):
        return
    layers = (body.layer1, body.layer2, body.layer3, body.layer4)
    if tuple(map(len, layers)) != (3, 4, 6, 3):
        return
    for layer in layers:
        for b in layer:
            if type(b) is not block_type or type(b.relu) is not nn.ReLU:
                return
            m = b.conv2
            if (
                type(m) is not nn.Conv2d
                or m.bias is not None
                or m.kernel_size != (3, 3)
                or m.padding != (1, 1)
                or m.padding_mode != "zeros"
                or m.stride not in ((1, 1), (2, 2))
                or m.in_channels != m.out_channels
                or m.groups != 1
                or m.dilation != (1, 1)
            ):
                return
            convs = [b.conv1, b.conv3]
            if b.downsample is not None:
                if (
                    len(b.downsample) != 2
                    or type(b.downsample[1]) is not FrozenBatchNorm2d
                ):
                    return
                convs.append(b.downsample[0])
            if any(
                type(m) is not nn.Conv2d
                or m.bias is not None
                or m.kernel_size != (1, 1)
                or m.padding != (0, 0)
                or m.stride not in ((1, 1), (2, 2))
                or m.groups != 1
                or m.dilation != (1, 1)
                for m in convs
            ):
                return
    if all(
        build() is not None
        for build in (build_cube, build_conv, build_gradient, build_affine)
    ):
        body.forward = partial(_features, body, coefficients)
