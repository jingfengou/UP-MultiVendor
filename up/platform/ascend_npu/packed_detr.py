"""Packed HF32 evaluation of the torchvision ResNet50 in Ascend DETR."""

from collections import OrderedDict
from functools import partial

import torch
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.resnet import Bottleneck

from up.utils.general.log_helper import default_logger as logger

from .compiler import active_stream
from .cube_conv import build_cube
from .packed_conv import bake, pack, unpack
from .packed_resnet import build_residual


def _layers(body):
    layers = (body.layer1, body.layer2, body.layer3, body.layer4)
    if tuple(map(len, layers)) != (3, 4, 6, 3):
        raise ValueError("Expected a ResNet50 backbone")
    for layer in layers:
        for block in layer:
            if type(block) is not Bottleneck or type(block.relu) is not nn.ReLU:
                raise ValueError("Expected a torchvision bottleneck")
            projection = None
            if block.downsample is not None:
                if len(block.downsample) != 2:
                    raise ValueError("Unsupported projection")
                projection = bake(block.downsample[0], hf32=True)
            yield (
                bake(block.conv1, hf32=True, relu=True),
                bake(block.conv2, hf32=True, relu=True),
                bake(block.conv3, hf32=True),
                projection,
            )


@torch.no_grad()
def pack_detector(body, incompatible_keys):
    """Rebuild packed filters after each load, once frozen BN has been folded."""
    if type(body) is not IntermediateLayerGetter:
        return
    fallback = partial(IntermediateLayerGetter.forward, body)
    body.forward = fallback
    if (
        body.return_layers != {"layer4": "0"}
        or tuple(body.keys())
        != ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
        or body.conv1.weight.device.type != "npu"
        or not torch.npu.conv.allow_hf32
    ):
        return
    try:
        blocks = tuple(_layers(body))
    except (ValueError, KeyError):
        return
    add = build_residual()
    if add is None or build_cube() is None:
        return
    device = body.conv1.weight.device
    disabled = False

    def features(x):
        nonlocal disabled
        import torch_npu

        if (
            disabled
            or body.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
            or not torch.npu.conv.allow_hf32
            or x.device != device
            or x.dtype != torch.float32
            or x.ndim != 4
            or x.shape[1] != 3
            or not 0 < len(x) <= 8
            or min(x.shape[2:]) < 32
            or max(x.shape[2:]) > 1536
            or torch_npu.get_npu_format(x) not in (0, 2)
        ):
            return fallback(x)
        try:
            with torch.npu.device(device):
                z = pack(body.maxpool(body.relu(body.bn1(body.conv1(x)))))
                for a, b, c, projection in blocks:
                    skip = projection(z) if projection else z
                    value = c(b(a(z)))
                    if value.shape != skip.shape:
                        raise ValueError("Unexpected residual shape")
                    z = torch.empty_like(value)
                    add(
                        active_stream(),
                        value.data_ptr(),
                        skip.data_ptr(),
                        z.data_ptr(),
                        z.numel(),
                    )
                return OrderedDict([("0", unpack(z))])
        except (RuntimeError, ValueError) as exc:
            disabled = True
            logger.warning(
                "Using standard DETR backbone after packed convolution error: %s", exc
            )
            return fallback(x)

    body.forward = features
