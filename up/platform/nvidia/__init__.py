from up.platform.native import register_native_ops
from up.runtime.backend import register_backend

register_backend(
    "nvidia",
    visibility_env="CUDA_VISIBLE_DEVICES",
    device_type="cuda",
    dist_backend="nccl",
    backend_class=__name__ + ".runtime",
)
register_native_ops(
    "nvidia",
    __name__ + ".native_ops:NativeOps",
    extension_loader=__name__ + ".native_ops:load_binary",
)
