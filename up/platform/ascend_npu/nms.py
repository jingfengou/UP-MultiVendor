"""Ascend binding for the continuous-coordinate detection NMS."""

import os

import torch

from up.platform.torch_native import continuous_nms

from .block_nms import block_nms


def nms(boxes, scores, threshold):
    """Return kept xyxy box indices on NPU, suppressing IoU strictly above threshold."""
    if (
        os.getenv("UP_ASCEND_BLOCK_NMS") == "1"
        and boxes.device.type == "npu"
        and boxes.device == scores.device
        and boxes.dtype == scores.dtype == torch.float32
    ):
        return block_nms(boxes, scores, threshold, stable=False)
    return continuous_nms(boxes, scores, threshold)
