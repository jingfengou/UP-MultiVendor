"""Keep PAP's regular 512-pixel training pyramid in the backbone's C8 layout."""

from functools import partial

import torch
from torch import nn

from up.models.model_helper import ModelHelper
from up.tasks.det.models.necks.fpn import FPN
from up.utils.general.global_flag import DEPLOY_FLAG
from up.utils.general.log_helper import default_logger as logger

from . import pap_backbone, pap_rpn
from .packed_conv import Packed
from .pap_overlap import assignment_stream, optimize_assignment
from .pap_pool import optimize_pool, project_pair
from .pap_pyramid_grad import build_merge, split
from .pap_upsample import upsample_add
from .subsample import subsample_packed


def _supported(neck):
    if (
        type(neck) is not FPN
        or neck.inplanes != [256, 512, 1024, 2048]
        or (neck.start_level, neck.num_level, neck.outplanes) != (2, 5, 256)
        or neck.outstrides != (4, 8, 16, 32, 64)
        or neck.downsample != "pool"
        or neck.upsample != "nearest"
    ):
        return False
    pool = neck.p6_pool
    if (
        type(pool) is not nn.MaxPool2d
        or (pool.kernel_size, pool.stride, pool.padding, pool.dilation) != (1, 2, 0, 1)
        or pool.return_indices
        or pool.ceil_mode
    ):
        return False
    for i, channels in enumerate(neck.inplanes, 2):
        for layer, c, k in (
            (getattr(neck, f"c{i}_lateral"), channels, 1),
            (getattr(neck, f"p{i}_conv"), 256, 3),
        ):
            if (
                type(layer) is not nn.Conv2d
                or layer.bias is None
                or layer.weight.shape != (256, c, k, k)
                or layer.stride != (1, 1)
                or layer.padding != (k // 2, k // 2)
                or layer.dilation != (1, 1)
                or layer.padding_mode != "zeros"
                or layer.groups != 1
            ):
                return False
    return True


def _conv(layer, x):
    return Packed.apply(x, layer.weight, 1, layer.padding[0], layer.bias)


def _levels(neck, features):
    lateral = [
        _conv(getattr(neck, f"c{i}_lateral"), x) for i, x in enumerate(features, 2)
    ]
    levels = []
    for i in reversed(range(4)):
        x = lateral[i]
        if i < 3:
            x = upsample_add(x, lateral[i + 1])
            lateral[i] = x
        levels.append(_conv(getattr(neck, f"p{i + 2}_conv"), x))
    levels.reverse()
    levels.append(subsample_packed(levels[-1]))
    return levels


def _channels_last(x):
    n, c, h, w, r = x.shape
    return x.permute(0, 2, 3, 1, 4).reshape(n, h, w, c * r).permute(0, 3, 1, 2)


def _forward(model, input):
    stages = tuple(model.children())
    if (
        not model.training
        or DEPLOY_FLAG.flag
        or tuple(model._modules)[:3] != ("backbone", "neck", "roi_head")
        or getattr(model.neck.forward, "__func__", None) is not FPN.forward
        or not pap_backbone.accepts_image(model.backbone, input["image"])
        or any(
            not m.training
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            for m in stages[:3]
        )
        or getattr(model.backbone.forward, "func", None) is not pap_backbone._features
        or getattr(model.roi_head.forward, "func", None) is not pap_rpn._forward
    ):
        return ModelHelper.forward(model, input)

    image = input["image"]
    try:
        with torch.npu.device(image.device):
            stream = (
                assignment_stream(stages[3], input, image.device)
                if len(stages) > 3
                else None
            )
            features = pap_backbone.backbone_levels(model.backbone, image)
            levels = _levels(model.neck, features)
            # RPN consumes C8. ROIAlign consumes contiguous pixels. Merge
            # their two gradients in one pass on the two largest levels.
            if build_merge() is not None:
                pairs = [
                    split(x) if x.size(2) in (64, 128) else (x, _channels_last(x))
                    for x in levels
                ]
                levels, pixels = map(list, zip(*pairs, strict=True))
            else:
                pixels = [_channels_last(x) for x in levels]
            output = pap_rpn.packed_predictions(model.roi_head, levels)
            output["features"] = pixels
            output["strides"] = model.neck.get_outstrides()
    except (RuntimeError, ValueError) as exc:
        model.forward = partial(ModelHelper.forward, model)
        logger.warning("Using standard PAP pyramid after CANN error: %s", exc)
        return ModelHelper.forward(model, input)

    if stream is not None:
        input["_pap_stream"] = stream
        input.setdefault("_pap_targets", {})
    input.update(output)
    i = 3
    while i < len(stages):
        if i + 1 < len(stages) and project_pair(stages[i], stages[i + 1], input):
            i += 2
        else:
            input.update(stages[i](input))
            i += 1
    return input


def optimize_pap_pyramid(model):
    for net in model.modules():
        if (
            type(net) is ModelHelper
            and getattr(net.forward, "__func__", None) is ModelHelper.forward
            and tuple(net._modules)[:3] == ("backbone", "neck", "roi_head")
            and getattr(net.backbone.forward, "func", None) is pap_backbone._features
            and getattr(net.roi_head.forward, "func", None) is pap_rpn._forward
            and _supported(net.neck)
        ):
            # Build the optional C8 kernels with the rest of the pyramid. Each
            # cached builder owns its fallback. No example batch is consumed.
            from .filter_layout import _kernel as build_layout
            from .pap_targets import _build_compact as build_compact
            from .pap_upsample import _build as build_upsample
            from .subsample import _packed_kernel as build_sample

            for build in (
                build_layout,
                build_sample,
                build_merge,
                build_upsample,
                build_compact,
            ):
                build()
            net.forward = partial(_forward, net)
            optimize_pool(net)
            children = tuple(net.children())
            if len(children) > 3:
                optimize_assignment(children[3])
