"""Cambricon MLU runtime entry selected by runtime.platform=cambricon_mlu."""

import gc
import warnings
from importlib.util import find_spec

import torch

from up.runtime.backend import RuntimeBackend

# This release repeats the same randperm for a given length across seeds.
_tested_mlu_version = False
_randperm_prefix = None
if torch.__version__.split("+")[0] == "2.11.0" and find_spec("torch_mlu") is not None:
    import torch_mlu

    _tested_mlu_version = torch_mlu.__version__.split("+")[0] == "1.33.1"
    if _tested_mlu_version and find_spec(__package__ + "._sampling") is not None:
        from ._sampling import randperm_prefix as _randperm_prefix


def _freeze_annotations(worker_id):
    # Called once in the data worker after seeding. New objects still use ordinary GC.
    gc.freeze()


class Backend(RuntimeBackend):
    """Use torch_mlu for device management and CNCL for collectives."""

    @property
    def is_mlu590(self):
        return _tested_mlu_version and "MLU590" in self.module.get_device_name(
            self.device
        )

    @property
    def use_fused_inference(self):
        return self.purpose == "inference" and self.is_mlu590

    def optimize_fused_inference(self, module, *, options=None):
        if self.use_fused_inference:
            from .inference import optimize_fused_inference

            optimize_fused_inference(module)

    def optimize_train_loader(self, loader):
        if self.purpose != "training" or not self.is_mlu590:
            return
        from up.tasks.det.plugins.detr.data.data_builder import DetrLoader

        # Spawned workers would otherwise rescan the full COCO annotation graph
        # during an epoch, stalling other ranks at their next collective.
        if isinstance(loader, DetrLoader):
            data = loader.loader
            if data.num_workers and data.worker_init_fn is None:
                data.worker_init_fn = _freeze_annotations

    def optimize_model(self, model):
        if not self.is_mlu590:
            return
        if self.purpose == "inference":
            from .inference import prepare_detr_inference

            prepare_detr_inference(model)
            return
        if self.purpose != "training":
            return
        if find_spec(__package__ + "._detr") is not None:
            from .detr_train import optimize_detr_training

            optimize_detr_training(model)
        self._yolo_detection = False
        if find_spec(__package__ + "._yolo") is not None:
            from .yolo_train import optimize_yolo_training

            self._yolo_detection = optimize_yolo_training(model)
        if (
            find_spec(__package__ + "._bn") is not None
            and find_spec(__package__ + "._resnet") is not None
        ):
            from .resnet_train import optimize_resnet_training

            optimize_resnet_training(model)

    @property
    def yolo_kernels(self):
        if getattr(self, "_yolo_detection", False):
            from . import yolo_train

            return yolo_train
        return None

    def build_muon_transform(self, orthogonalize):
        kernels = self.yolo_kernels
        return kernels.GroupedMuon(orthogonalize) if kernels is not None else None

    @property
    def dataloader_pin_memory(self):
        return False

    def randperm_prefix(self, n, count, device):
        if not _tested_mlu_version or device.type != "mlu":
            return super().randperm_prefix(n, count, device)
        if _randperm_prefix is not None and 0 < count < n <= 2_000_000:
            return _randperm_prefix(n, count).to(device)
        return torch.randperm(n, device="cpu")[:count].to(device)

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """Apply the supported CNNL and MLU matmul policies."""
        options = dict(options or {})
        supported = {"benchmark", "deterministic", "allow_tf32", "conv_allow_tf32"}
        if legacy_nocudnn or set(options) - supported:
            raise NotImplementedError("Unsupported MLU runtime.dnn option")
        if any(type(value) is not bool for value in options.values()):
            raise ValueError("MLU runtime DNN options must be boolean")
        if not options:
            return

        if options.get("benchmark"):
            warnings.warn(
                "CNNL selects convolution algorithms internally; "
                "runtime.dnn.benchmark=True has no effect on MLU590.",
                RuntimeWarning,
                stacklevel=2,
            )

        if "deterministic" in options:
            torch.backends.cnnl.deterministic = options["deterministic"]
        if "allow_tf32" in options:
            torch.backends.mlu.matmul.allow_tf32 = options["allow_tf32"]
        convolution = options.get("conv_allow_tf32", options.get("allow_tf32"))
        if convolution is not None:
            torch.backends.cnnl.allow_tf32 = convolution

    def dnn_state(self):
        return {
            "deterministic": torch.backends.cnnl.deterministic,
            "cnnl_tf32": torch.backends.cnnl.allow_tf32,
            "matmul_tf32": torch.backends.mlu.matmul.allow_tf32,
        }

    def configure_determinism(self, enabled):
        super().configure_determinism(enabled)
        self.configure_dnn({"deterministic": enabled})
