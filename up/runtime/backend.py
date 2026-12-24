"""按平台选择 PyTorch 设备接口、通信后端和 UP 专用算子。"""

import importlib
import os

import torch

from up.platform.native import build_native_ops

_PLATFORMS = {}
_runtime = None
_backend_classes = {}
_visibility_env = {}


class RuntimeBackend:
    """进程内的设备与通信配置。platform 区分共用同一设备类型的厂商。"""

    required_start_method = "spawn"
    use_fused_inference = False
    use_sparse_yolo_targets = False
    overlap_yolo_cache = False
    yolo_kernels = None

    def __init__(self, platform, *, purpose="training"):
        """加载注册平台的设备模块。purpose 区分训练和独立推理。"""
        if platform not in _PLATFORMS:
            raise ValueError("Unknown runtime.platform: {}".format(platform))
        if purpose not in ("training", "inference"):
            raise ValueError("purpose must be training or inference")
        self.platform = platform
        self.purpose = purpose
        self.pid = os.getpid()
        self.device_type, self.dist_backend, device_module = _PLATFORMS[platform]
        if device_module is not None:
            # 先导入 torch_npu/torch_mlu 注册设备，之后才能取得 torch.npu/torch.mlu。
            try:
                importlib.import_module(device_module)
            except ImportError as error:
                raise RuntimeError(
                    "{} requires a matching {} installation: {}".format(
                        platform, device_module, error
                    )
                ) from error
        self.module = getattr(torch, self.device_type, None)
        if self.module is None:
            raise RuntimeError(
                "{} does not provide torch.{}".format(platform, self.device_type)
            )

    @property
    def device(self):
        """返回当前进程的 torch.device，设备索引按可见卡编号。"""
        return torch.device(self.device_type, self.module.current_device())

    @property
    def amp(self):
        """返回当前设备的 autocast 和 GradScaler 接口。"""
        return self.module.amp

    @property
    def dataloader_pin_memory(self):
        return self.module.is_available()

    def set_device(self, local_rank):
        """按 local_rank 绑定可见设备。"""
        if local_rank < 0 or local_rank >= self.module.device_count():
            raise RuntimeError(
                "Local rank {} exceeds visible device count".format(local_rank)
            )
        self.module.set_device(local_rank)

    def sync_batch_norm(
        self, input, weight, bias, mean, variance, eps, momentum, group
    ):
        """在 group 内同步 BatchNorm，更新 TaskBN 传入的均值和方差。"""
        import torch.distributed as dist
        from torch.nn.modules._functions import SyncBatchNorm

        return SyncBatchNorm.apply(
            input,
            weight,
            bias,
            mean,
            variance,
            eps,
            momentum,
            group,
            dist.get_world_size(group),
        )

    def memory_available(self, device, needed_memory, reserve_bytes=0.5 * 1024**3):
        """判断扣除预留量后的显存是否充足。容量和预留量均按字节计算。"""
        if device.type == "cpu" or not self.module.is_available():
            return False
        total = self.module.get_device_properties(device.index).total_memory
        allocated = self.module.memory_allocated(device)
        return needed_memory < total - allocated - reserve_bytes

    def randperm_prefix(self, n, count, device):
        """只返回采样需要的前 count 个索引，保持 randperm 的随机数消耗。"""
        return torch.randperm(n, device=device)[:count]

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """应用配方中的 DNN 开关。非 CUDA 设备遇到显式设置时报告不支持。"""
        options = dict(options or {})
        valid = {
            "enabled",
            "benchmark",
            "deterministic",
            "allow_tf32",
            "conv_allow_tf32",
        }
        if set(options) - valid or any(
            type(value) is not bool for value in options.values()
        ):
            raise ValueError("runtime.dnn accepts boolean {}".format(sorted(valid)))
        if legacy_nocudnn:
            if options.get("enabled") is True:
                raise ValueError("--nocudnn conflicts with runtime.dnn.enabled=true")
            options["enabled"] = False
        elif legacy_nocudnn is not None and self.device_type == "cuda":
            # Preserve the original Runner default without overriding explicit YAML.
            options.setdefault("enabled", True)
        if not options:
            return
        if self.device_type != "cuda":
            raise NotImplementedError(
                "{}: runtime.dnn {} needs a verified vendor policy; "
                "cuDNN flags cannot control CANN/CNNL".format(
                    self.platform, sorted(options)
                )
            )
        api = torch.backends.cudnn
        # The shared flag keeps its legacy meaning. The optional override only affects convolutions.
        matmul_tf32 = options.get("allow_tf32")
        if "conv_allow_tf32" in options:
            options["allow_tf32"] = options.pop("conv_allow_tf32")
        for name in options:
            if not hasattr(api, name):
                raise NotImplementedError(
                    "{} does not expose the DNN policy {}".format(self.platform, name)
                )
        for name, value in options.items():
            setattr(api, name, value)
        if matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32

    def build_muon_transform(self, orthogonalize):
        """Optionally accelerate a list of independent Muon matrices."""
        return None

    def optimize_model(self, model):
        """Install optional device kernels before loading weights and building DDP."""

    def optimize_train_loader(self, loader):
        """Prepare optional platform-specific batch reads before workers start."""

    def build_prediction_writer(self, engine):
        """Optionally process and write local CPU batches in input order."""
        return None

    def build_detr_batch(self, transform, *, training=False):
        """Optionally prepare DETR images from packed RGB bytes."""
        return None

    def optimize_fused_inference(self, module, *, options=None):
        """Apply platform-specific changes after folding inference weights."""

    def dnn_state(self):
        """Report the numerical policy exposed by this backend."""
        if self.device_type != "cuda":
            return {}
        return {
            "benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        }

    def configure_amp(self, enabled):
        """Apply optional platform policies once training AMP state is resolved."""

    def configure_determinism(self, enabled):
        """Set the algorithm and device-library policies for deterministic training."""
        torch.use_deterministic_algorithms(enabled, warn_only=enabled)
        if self.device_type == "cuda":
            self.configure_dnn({"deterministic": enabled})
            if enabled:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            else:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def register_backend(
    platform,
    *,
    device_type,
    dist_backend,
    device_module=None,
    visibility_env=None,
    backend_class=RuntimeBackend,
    replace=False,
):
    """在 setup_runtime 选择平台前注册设备类型、通信后端和可选的厂商设备模块。

    backend_class 可覆盖厂商特有的设备接口。替换已有注册项时传入 replace=True。
    """
    if _runtime is not None and _runtime.platform == platform:
        raise RuntimeError(
            "Register device adapters before setup_runtime selects that platform"
        )
    if platform in _PLATFORMS and not replace:
        raise ValueError("Platform already registered: " + platform)
    _PLATFORMS[platform] = (device_type, dist_backend, device_module)
    _backend_classes[platform] = backend_class
    _visibility_env[platform] = visibility_env


def visibility_env(platform):
    """Return the device mask variable without initializing an accelerator."""
    if platform not in _PLATFORMS:
        raise ValueError("Unknown runtime.platform: " + str(platform))
    return _visibility_env[platform]


def initialize_runtime(platform, *, purpose="training"):
    """为当前进程准备已选平台的设备和算子。"""
    global _runtime
    backend_class = _backend_classes[platform]
    if isinstance(backend_class, str):
        backend_class = importlib.import_module(backend_class).Backend
    runtime = backend_class(platform, purpose=purpose)
    if not runtime.module.is_available():
        raise RuntimeError(f"{platform} is unavailable in this PyTorch environment")
    runtime.native_ops = build_native_ops(runtime)
    _runtime = runtime
    return runtime


def setup_runtime(config, *, purpose="training"):
    """从任务配置选择平台，检查设备类型并初始化运行时。"""
    options = config.get("runtime", {})
    platform = options.get("platform") or os.getenv("PLATFORM")
    if not platform:
        raise ValueError("Select a platform with runtime.platform or PLATFORM")
    if platform not in _PLATFORMS:
        raise ValueError(f"Unknown runtime.platform: {platform}")
    expected_device = _PLATFORMS[platform][0]
    device = options.get("device")
    if device is not None and str(device).partition(":")[0] != expected_device:
        raise ValueError(
            f"runtime.device={device} conflicts with runtime.platform={platform}; "
            f"expected {expected_device}"
        )
    return initialize_runtime(platform, purpose=purpose)


def get_runtime():
    """读取当前进程在任务启动时初始化的运行时。"""
    if _runtime is None or _runtime.pid != os.getpid():
        raise RuntimeError("Call setup_runtime() before using devices in this process")
    return _runtime
