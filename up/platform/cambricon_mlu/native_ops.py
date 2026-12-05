"""NativeOps bindings for Cambricon MLU.

See up.platform.native.NativeOps for input, output and gradient contracts.
"""

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract

from . import (
    cpp_focal,
    cpp_ops,
    cpp_regions,
    focal_ops,
    geometry_ops,
    region_ops,
)


class NativeOps(NativeOpsContract):
    """Use registered MLU operators where compatible with UP semantics."""

    naive_nms = staticmethod(cpp_ops.naive_nms)
    overlap = staticmethod(cpp_ops.overlap)
    sigmoid_focal = staticmethod(cpp_ops.sigmoid_focal)

    def capabilities(self):
        references = {
            **dict.fromkeys(("overlap", "naive_nms", "sigmoid_focal"), torch_native),
            **dict.fromkeys(
                ("roi_align", "psroi_align", "psroi_pool", "deform_conv"), region_ops
            ),
            **dict.fromkeys(("softmax_focal", "cross_focal"), focal_ops),
            **dict.fromkeys(
                (
                    "bev_iou",
                    "iou3d",
                    "nms3d",
                    "nms3d_normal",
                    "points_in_boxes",
                    "roiaware",
                    "roipoint",
                ),
                geometry_ops,
            ),
        }
        capabilities = super().capabilities()
        for operation, provider in references.items():
            if not cpp_ops._enabled(operation):
                capabilities[operation]["provider"] = provider.__name__
        return capabilities

    roi_align = staticmethod(region_ops.roi_align)
    psroi_align = staticmethod(cpp_regions.psroi_align)
    psroi_pool = staticmethod(cpp_regions.psroi_pool)
    deform_conv = staticmethod(region_ops.deform_conv)
    softmax_focal = staticmethod(cpp_focal.softmax_focal)
    cross_focal = staticmethod(cpp_focal.cross_focal)

    bev_iou = staticmethod(geometry_ops.bev_iou)
    iou3d = staticmethod(geometry_ops.iou3d)
    nms3d = staticmethod(geometry_ops.nms3d)
    nms3d_normal = staticmethod(geometry_ops.nms3d_normal)
    points_in_boxes = staticmethod(geometry_ops.points_in_boxes)
    roiaware = staticmethod(geometry_ops.roiaware)
    roipoint = staticmethod(geometry_ops.roipoint)
