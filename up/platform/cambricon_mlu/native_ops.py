"""NativeOps bindings for Cambricon MLU.

See up.platform.native.NativeOps for input, output and gradient contracts.
"""

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract

from . import focal_ops, geometry_ops, region_ops
from .nms import naive_nms, nms


class NativeOps(NativeOpsContract):
    """Use registered MLU operators where compatible with UP semantics."""

    nms = staticmethod(nms)
    naive_nms = staticmethod(naive_nms)
    overlap = staticmethod(torch_native.overlap)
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
