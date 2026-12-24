"""NativeOps bindings for Cambricon MLU.

See up.platform.native.NativeOps for input, output and gradient contracts.
"""

from importlib.util import find_spec

import torch

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract
from up.utils.general.global_flag import ALIGNED_FLAG

from . import focal_ops, geometry_ops, region_ops
from .nms import naive_nms, nms
from .runtime import _tested_mlu_version

if find_spec(__package__ + "._batch") is not None:
    from . import _batch
else:
    _batch = None


if _tested_mlu_version and find_spec(__package__ + "._rpn") is not None:
    from . import _rpn
else:
    _rpn = None


if _tested_mlu_version and find_spec(__package__ + "._pap_rank") is not None:
    from . import _pap_rank
else:
    _pap_rank = None


if _tested_mlu_version and find_spec(__package__ + "._sampling") is not None:
    from . import _sampling
else:
    _sampling = None

if _tested_mlu_version and find_spec(__package__ + "._bn") is not None:
    from . import bn
else:
    bn = None

if hasattr(_rpn, "batch_match") and hasattr(_sampling, "batch_prefix"):
    from . import targets
else:
    targets = None


class NativeOps(NativeOpsContract):
    """Use registered MLU operators where compatible with UP semantics."""

    if bn is not None:
        frozen_bottleneck = staticmethod(bn.frozen_bottleneck)

    if targets is not None:
        rpn_targets = staticmethod(targets.rpn_targets)
        roi_targets = staticmethod(targets.roi_targets)
        positive_targets = staticmethod(targets.positive_targets)

    if _pap_rank is not None:
        pap_quality_curves = getattr(_pap_rank, "quality_curves", False)
        pap_rank = staticmethod(_pap_rank.pap_rank)

    if _batch is not None:

        @staticmethod
        def grouped_nms(boxes, ranks, threshold, limit):
            coords = boxes.clone(memory_format=torch.contiguous_format)
            if ALIGNED_FLAG.offset:
                coords[..., 2:] += ALIGNED_FLAG.offset
            return _batch.grouped_nms(coords, ranks.contiguous(), threshold, limit)

    nms = staticmethod(nms)
    naive_nms = staticmethod(naive_nms)

    if _rpn is not None:
        rpn_proposals = staticmethod(_rpn.proposals)
        if hasattr(_rpn, "proposals_aligned"):
            rpn_proposals_aligned = staticmethod(_rpn.proposals_aligned)
        encode_box_targets = staticmethod(_rpn.encode_targets)
        if hasattr(_rpn, "merge_proposals"):
            merge_proposals = staticmethod(_rpn.merge_proposals)
        if hasattr(_rpn, "decoded_giou"):
            decoded_giou = staticmethod(_rpn.decoded_giou)

    @staticmethod
    def overlap(b1, b2, mode="IoU"):
        if (
            _rpn is not None
            and mode == "IoU"
            and ALIGNED_FLAG.offset == 1
            and b1.device.type == "mlu"
            and b1.dtype == b2.dtype == torch.float32
            and b1.shape[0] >= 4096
            and 0 < b2.shape[0] <= 512
        ):
            return _rpn.anchor_iou(b1, b2)
        return torch_native.overlap(b1, b2, mode)

    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)

    roi_align = staticmethod(region_ops.roi_align)
    psroi_align = staticmethod(region_ops.psroi_align)
    psroi_pool = staticmethod(region_ops.psroi_pool)
    deform_conv = staticmethod(region_ops.deform_conv)
    softmax_focal = staticmethod(focal_ops.softmax_focal)
    cross_focal = staticmethod(focal_ops.cross_focal)

    bev_iou = staticmethod(geometry_ops.bev_iou)
    iou3d = staticmethod(geometry_ops.iou3d)
    nms3d = staticmethod(geometry_ops.nms3d)
    nms3d_normal = staticmethod(geometry_ops.nms3d_normal)
    points_in_boxes = staticmethod(geometry_ops.points_in_boxes)
    roiaware = staticmethod(geometry_ops.roiaware)
    roipoint = staticmethod(geometry_ops.roipoint)
