"""Blocked training convolutions for PAP's three-anchor sigmoid RPN."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.faster_rcnn.heads import NaiveRPN
from up.utils.general.log_helper import default_logger as logger

from .cube_conv import build_cube
from .packed_conv import Packed, build_conv, pack, unpack


def _supported(head):
    if (
        head.num_level != 5
        or head.num_anchors != 3
        or type(head.relu3x3) is not nn.ReLU
    ):
        return False
    for conv, out, kernel in (
        (head.conv3x3, 256, 3),
        (head.conv_cls, 3, 1),
        (head.conv_loc, 12, 1),
    ):
        if (
            type(conv) is not nn.Conv2d
            or conv.bias is None
            or conv.weight.shape != (out, 256, kernel, kernel)
            or conv.bias.shape != (out,)
            or conv.padding != (kernel // 2,) * 2
            or conv.stride != (1, 1)
            or conv.dilation != (1, 1)
            or conv.groups != 1
            or conv.padding_mode != "zeros"
        ):
            return False
    return True


def _forward(head, input):
    features = input["features"]
    if (
        not head.training
        or not torch.is_grad_enabled()
        or len(features) != 5
        or features[0].device.type != "npu"
        or torch.is_autocast_enabled("npu")
        or torch.npu.conv.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
        or any(
            t.shape != (16, 256, 128 >> level, 128 >> level)
            for level, t in enumerate(features)
        )
    ):
        return NaiveRPN.forward(head, input)

    import torch_npu

    device = features[0].device
    if any(
        t.device != device
        or t.dtype != torch.float32
        or not t.is_contiguous()
        or torch_npu.get_npu_format(t) not in (0, 2)
        for t in (*features, *head.parameters())
    ):
        return NaiveRPN.forward(head, input)

    try:
        with torch.npu.device(device):
            # Only 15 of the 16 output lanes are logical channels. Concatenating at
            # each forward keeps optimizer parameters and checkpoint keys intact.
            cls, loc = head.conv_cls, head.conv_loc
            weight = F.pad(
                torch.cat((cls.weight, loc.weight)), (0, 0, 0, 0, 0, 0, 0, 1)
            )
            bias = F.pad(torch.cat((cls.bias, loc.bias)), (0, 1))
            stem = head.conv3x3
            predictions = []
            for feature in features:
                x = Packed.apply(pack(feature), stem.weight, 1, 1, stem.bias)
                both = Packed.apply(torch.relu(x), weight, 1, 0, bias)
                y = unpack(both)
                predictions.append((y[:, :3].contiguous(), y[:, 3:15].contiguous()))
            return {"preds": predictions, "rpn_preds": predictions}
    except (RuntimeError, ValueError) as exc:
        head.forward = partial(NaiveRPN.forward, head)
        logger.warning("Using standard RPN after CANN error: %s", exc)
        return NaiveRPN.forward(head, input)


def optimize_pap_rpn(model):
    for head in model.modules():
        if type(head) is NaiveRPN and _supported(head):
            if build_cube() is not None and build_conv() is not None:
                head.forward = partial(_forward, head)
