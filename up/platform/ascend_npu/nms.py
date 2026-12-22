"""Ascend detection NMS bindings."""

import torch
from torch.nn import functional as F

from up.platform.torch_native import continuous_nms, presorted_nms_inputs


@torch.no_grad()
def naive_nms(dets, thresh, *, offset):
    """CANN consumes presorted [x1,y1,x2,y2,score,0,0,0] rows."""
    boxes, ranks = presorted_nms_inputs(dets, offset=offset)
    if not len(boxes):
        return dets.new_empty((0,), dtype=torch.long)
    import torch_npu

    rows = F.pad(torch.cat((boxes, ranks[:, None]), dim=1), (0, 3))
    _, indices, mask = torch_npu.npu_nms_with_mask(rows, float(thresh))
    return indices[mask.bool()].long()


def nms(boxes, scores, threshold):
    """Return kept xyxy box indices on NPU, suppressing IoU strictly above threshold."""
    return continuous_nms(boxes, scores, threshold)
