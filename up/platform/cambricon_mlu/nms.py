"""Cambricon binding for continuous-coordinate detection NMS."""

import os

import torch

from up.platform.torch_native import continuous_nms, presorted_nms_inputs


@torch.no_grad()
def naive_nms(dets, thresh, *, offset):
    """Run UP proposal and class NMS in one MLU call per sorted group."""
    from torchvision.ops import nms as torchvision_nms

    boxes, ranks = presorted_nms_inputs(dets, offset=offset)
    if not len(boxes):
        return dets.new_empty((0,), dtype=torch.long)
    return torchvision_nms(boxes, ranks, float(thresh)).long()


@torch.no_grad()
def _native_nms_fp32(boxes, scores, threshold):
    """Use the torchvision operator registered by torch_mlu."""
    from torchvision.ops import nms as torchvision_nms

    order = scores.argsort(descending=True)
    # Keep UP's tie order by passing distinct ranks to the vendor kernel.
    rank = torch.arange(order.numel(), 0, -1, device=boxes.device, dtype=torch.float32)
    kept = torchvision_nms(boxes[order].contiguous(), rank, float(threshold))
    return order[kept]


def nms(boxes, scores, threshold):
    """Return same-device int64 indices into continuous xyxy boxes."""
    if (
        os.getenv("UP_MLU_NATIVE_NMS") == "1"
        and boxes.device.type == "mlu"
        and boxes.dtype == torch.float32
        and scores.device == boxes.device
        and scores.dtype == torch.float32
        and boxes.numel()
    ):
        return _native_nms_fp32(boxes, scores, threshold)
    return continuous_nms(boxes, scores, threshold)
