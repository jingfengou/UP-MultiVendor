"""Packed YOLO26s one-to-one head for fixed-shape inference."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.yolo26.models.head import Detect, make_anchors

from . import cube_conv
from .packed_conv import bake, pack_weight


def _projection(conv, depthwise):
    weight, bias = conv.weight, conv.bias
    c = conv.out_channels
    if (
        bias is None
        or conv.stride != (1, 1)
        or conv.dilation != (1, 1)
        or conv.padding_mode != "zeros"
        or weight.dtype != torch.float32
        or weight.device.type != "npu"
        or bias.device != weight.device
    ):
        raise ValueError("Unsupported YOLO projection")
    if depthwise:
        if (
            c not in (128, 256, 512)
            or c != conv.groups
            or c != conv.in_channels
            or weight.shape != (c, 1, 3, 3)
            or conv.padding != (1, 1)
        ):
            raise ValueError("Expected a 3x3 depthwise convolution")
        # Pack a diagonal group once. The kernel reads only its own channel group.
        diagonal = torch.eye(64, device=weight.device, dtype=weight.dtype).repeat(
            c // 64, 1
        )
        weight = weight * diagonal[:, :, None, None]
    else:
        if (
            (conv.in_channels, c) not in ((32, 4), (128, 80))
            or conv.kernel_size != (1, 1)
            or conv.padding != (0, 0)
            or conv.groups != 1
        ):
            raise ValueError("Expected a YOLO box or class projection")
        if c == 4:
            weight = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, 12))
            bias = F.pad(bias, (0, 12))
    blocked = pack_weight(weight)

    def run(x):
        return cube_conv.project_head(x, blocked, bias, c, depthwise=depthwise)

    return run


def _predict(head, features):
    # Keep the top-k selection order and class tie handling of Detect.decode.
    grids = [x.permute(0, 1, 4, 2, 3) for x in features]
    if head.shape != grids[0].shape:
        head.anchors, head.strides = make_anchors(grids, head.stride)
        head.shape = grids[0].shape
    offsets = torch.cat(
        [m(x) for m, x in zip(head.one2one_cv2, features, strict=True)], 1
    )
    left, right = offsets.chunk(2, -1)
    boxes = torch.cat((head.anchors - left, head.anchors + right), -1) * head.strides
    scores = torch.cat(
        [m(x) for m, x in zip(head.one2one_cv3, features, strict=True)], 1
    ).sigmoid()
    indices = scores.amax(-1).topk(head.max_det)[1].unsqueeze(-1)
    candidates = scores.gather(1, indices.expand(-1, -1, head.nc))
    values, classes = candidates.flatten(1).topk(head.max_det)
    indices = indices.gather(1, (classes // head.nc).unsqueeze(-1))
    boxes = boxes.gather(1, indices.expand(-1, -1, 4))
    return torch.cat(
        (boxes, values.unsqueeze(-1), (classes % head.nc).unsqueeze(-1).float()), -1
    )


def encode_head(head):
    if not (
        type(head) is Detect
        and head.end2end
        and head.export
        and not head.dynamic
        and head.reg_max == 1
        and head.nc == 80
        and head.nl == 3
        and head.max_det == 300
    ):
        raise ValueError("Expected a fixed 80-class YOLO26s detection head")
    for branch in (head.one2one_cv2, head.one2one_cv3):
        for level in branch:
            for layer in level[:-1]:
                for conv in layer.modules():
                    if type(conv) is nn.Conv2d:
                        conv.forward = (
                            bake(conv, hf32=True)
                            if conv.groups == 1
                            else _projection(conv, True)
                        )
            level[-1].forward = _projection(level[-1], False)
    head.forward = partial(_predict, head)
