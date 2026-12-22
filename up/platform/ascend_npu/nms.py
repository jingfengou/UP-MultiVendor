"""Ascend binding for the continuous-coordinate detection NMS."""

from up.platform.torch_native import continuous_nms


def nms(boxes, scores, threshold):
    """Return kept xyxy box indices on NPU, suppressing IoU strictly above threshold."""
    return continuous_nms(boxes, scores, threshold)
