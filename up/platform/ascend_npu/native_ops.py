"""昇腾 NPU 的 UP 算子绑定。"""

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract

from .nms import nms
from .pap import pap_linear


class NativeOps(NativeOpsContract):
    """复用设备上的 PyTorch 实现，其余操作继承公共接口。"""

    nms = staticmethod(nms)
    pap_linear = staticmethod(pap_linear)
    naive_nms = staticmethod(torch_native.naive_nms)
    overlap = staticmethod(torch_native.overlap)
    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)
