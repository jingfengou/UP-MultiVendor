"""昇腾 NPU 的 UP 算子绑定。"""

from importlib.util import find_spec

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract

from .nms import naive_nms, nms
from .overlap import overlap

if find_spec("torch_npu") is not None:
    from torch_npu.contrib.module.roi_align import roi_align as npu_roi_align
else:
    npu_roi_align = None


class NativeOps(NativeOpsContract):
    """复用设备上的 PyTorch 实现，其余操作继承公共接口。"""

    nms = staticmethod(nms)
    naive_nms = staticmethod(naive_nms)
    overlap = staticmethod(overlap)
    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)

    @staticmethod
    def roi_align(
        features,
        rois,
        pooled_h,
        pooled_w,
        spatial_scale,
        sampling_ratio,
        pooled_mode,
        *,
        aligned,
    ):
        """Use torch-npu's paired ROIAlign forward and feature backward."""
        if pooled_mode != "AVG":
            raise ValueError("UP RoIAlign supports AVG")
        if not len(rois):
            return features[:0, :, :1, :1].expand(0, -1, pooled_h, pooled_w)
        if npu_roi_align is None:
            raise RuntimeError("Ascend RoIAlign requires torch_npu")
        return npu_roi_align(
            features.contiguous(),
            rois.detach().to(features).contiguous(),
            (pooled_h, pooled_w),
            spatial_scale,
            sampling_ratio,
            aligned,
        )
