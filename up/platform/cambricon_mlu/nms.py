"""Cambricon binding for continuous-coordinate detection NMS."""

import os

import torch

from up.platform.torch_native import continuous_nms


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
        os.getenv("UP_MLU_NATIVE_NMS", "1") == "1"
        and boxes.device.type == "mlu"
        and boxes.dtype == torch.float32
        and scores.device == boxes.device
        and scores.dtype == torch.float32
        and 1 < boxes.size(0) <= 2**24
    ):
        return _native_nms_fp32(boxes, scores, threshold)
    return continuous_nms(boxes, scores, threshold)
