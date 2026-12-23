from up.platform.native import register_native_ops
from up.runtime.backend import register_backend

register_backend(
    "cambricon_mlu",
    visibility_env="MLU_VISIBLE_DEVICES",
    device_type="mlu",
    dist_backend="cncl",
    device_module="torch_mlu",
    backend_class=__name__ + ".runtime",
)
register_native_ops("cambricon_mlu", __name__ + ".native_ops:NativeOps")
