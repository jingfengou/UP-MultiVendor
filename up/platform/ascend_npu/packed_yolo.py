"""Inference-only NC1HWC0 path for the fixed YOLO26s detection topology."""

from copy import deepcopy

import torch
from torch import nn

from up.tasks.det.plugins.yolo26.models.blocks import C2PSA, SPPF, C3k2, PSABlock
from up.tasks.det.plugins.yolo26.models.network import YOLO26Network
from up.utils.general.log_helper import default_logger as logger

from .cube_conv import build_cube
from .packed_conv import bake, pack, unpack


def _nearest(x):
    n, c, h, w, lanes = x.shape
    return (
        x.unsqueeze(3)
        .unsqueeze(5)
        .expand(n, c, h, 2, w, 2, lanes)
        .reshape(n, c, h * 2, w * 2, lanes)
    )


def _convolution(layer):
    original = layer.forward
    if layer.in_channels == 3:
        return lambda image: pack(original(image))
    if (
        layer.groups != 1
        or layer.kernel_size not in ((1, 1), (3, 3))
        or (layer.kernel_size == (1, 1) and layer.in_channels % 16)
        or (layer.kernel_size == (3, 3) and layer.out_channels % 32)
    ):
        return lambda features: pack(original(unpack(features)))
    conv = bake(layer, hf32=True)
    # C3k2 splits can be views into a wider channel dimension.
    return lambda features: conv(features.contiguous())


def _encode(layer):
    if type(layer) is nn.Conv2d:
        layer.forward = _convolution(layer)
        return
    if type(layer) is nn.Upsample:
        if (
            layer.mode != "nearest"
            or layer.scale_factor != 2.0
            or layer.recompute_scale_factor
        ):
            raise ValueError("Unsupported resize")
        layer.forward = _nearest
        return
    if type(layer) is PSABlock:
        # Attention and its positional convolution consume planar features.
        _encode(layer.ffn)

        def attention(x):
            x = x + pack(layer.attn(unpack(x)))
            return x + layer.ffn(x)

        layer.forward = attention
        return
    if type(layer) is SPPF:
        _encode(layer.cv1)
        _encode(layer.cv2)

        def pyramid(x):
            levels = [unpack(layer.cv1(x))]
            for _ in range(3):
                levels.append(layer.m(levels[-1]))
            return x + layer.cv2(pack(torch.cat(levels, dim=1)))

        layer.forward = pyramid
        return
    if type(layer) is C3k2:
        # The concatenation starts with both halves in their original order.
        # Only the second half needs a view for the first bottleneck.
        def branches(x):
            stem = layer.cv1(x)
            parts = [stem]
            current = stem[:, stem.size(1) // 2 :]
            for block in layer.m:
                current = block(current)
                parts.append(current)
            return layer.cv2(torch.cat(parts, dim=1))

        layer.forward = branches
    if type(layer) is C2PSA:
        # Split equal channel groups instead of individual channels.
        def split(x):
            bypass, features = layer.cv1(x).chunk(2, dim=1)
            return layer.cv2(torch.cat((bypass, layer.m(features)), dim=1))

        layer.forward = split
    for child in layer.children():
        _encode(child)


@torch.no_grad()
def prepare_yolo(module, fallback):
    net = module.network
    head = net.model[-1]
    weight = next(net.parameters())
    if (
        type(net) is not YOLO26Network
        or net.training
        or len(net.model) != 24
        or not head.end2end
        or not head.export
        or weight.dtype != torch.float32
        or weight.device.type != "npu"
        or not torch.npu.conv.allow_hf32
        or build_cube() is None
    ):
        return fallback, head
    # Do not patch the original network. The fixed-layout graph shares only
    # read-only checkpoint parameters and has its own shape and anchor caches.
    try:
        shadow = deepcopy(net, {id(p): p for p in net.parameters()})
        for part in shadow.model[:-1]:
            _encode(part)
    except (RuntimeError, ValueError) as exc:
        logger.warning("Using standard YOLO26s network: %s", exc)
        return fallback, head
    packed_head = shadow.model[-1]
    predict = packed_head.forward
    packed_head.forward = lambda features: predict([unpack(x) for x in features])
    disabled = False

    def run(image):
        nonlocal disabled
        if (
            disabled
            or module.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
            or image.device != weight.device
            or image.shape != (8, 3, 640, 640)
            or not torch.npu.conv.allow_hf32
        ):
            return fallback(image)
        try:
            with torch.npu.device(image.device):
                return shadow(module.normalize_image(image, weight.dtype))
        except (ValueError, RuntimeError) as exc:
            disabled = True
            logger.warning(
                "Using standard YOLO26s network after packed convolution error: %s", exc
            )
            return fallback(image)

    return run, packed_head
