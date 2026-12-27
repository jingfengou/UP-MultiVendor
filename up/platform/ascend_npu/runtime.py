"""Ascend NPU device, HCCL and convolution precision policies."""

import warnings
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from up.runtime.backend import RuntimeBackend

_ORIG_CONV_FORWARD = nn.Conv2d._conv_forward


class _Stride2Subsample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        h, w = x.shape[2], x.shape[3]
        ctx.hw = (h, w)
        from .subsample import sample

        result = sample(x)
        ctx.tiled = result is not None
        if ctx.tiled:
            return result
        ph, pw = h & 1, w & 1
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        return x.reshape(
            x.shape[0], x.shape[1], x.shape[2] // 2, 2, x.shape[3] // 2, 2
        )[:, :, :, 0, :, 0].contiguous()

    @staticmethod
    def backward(ctx, grad_out):
        h, w = ctx.hw
        if ctx.tiled and not torch.is_grad_enabled():
            from .subsample import restore

            return restore(grad_out, h, w)
        n, c, ho, wo = grad_out.shape
        dx = torch.stack((grad_out, torch.zeros_like(grad_out)), dim=-1).reshape(
            n, c, ho, wo * 2
        )
        dx = torch.stack((dx, torch.zeros_like(dx)), dim=-2).reshape(
            n, c, ho * 2, wo * 2
        )
        if ho * 2 != h or wo * 2 != w:
            dx = dx[:, :, :h, :w]
        return dx


def _ascend_conv_forward(self, input, weight, bias):
    # Work around CANN 8.5.0 Conv2DBackpropFilter OOB / wrong gradients on 1x1 stride=2.
    if (
        input.device.type == "npu"
        and self.training
        and self.kernel_size == (1, 1)
        and self.stride == (2, 2)
        and self.padding == (0, 0)
        and self.dilation == (1, 1)
    ):
        return F.conv2d(
            _Stride2Subsample.apply(input),
            weight,
            bias,
            stride=1,
            padding=0,
            dilation=1,
            groups=self.groups,
        )
    return _ORIG_CONV_FORWARD(self, input, weight, bias)


class Backend(RuntimeBackend):
    """Apply CANN policies using the registered torch.npu module."""

    def __init__(self, platform, *, purpose="training"):
        super().__init__(platform, purpose=purpose)
        self._amp_enabled = False
        self._deterministic = False
        self._allow_internal_format = False
        self._sync_internal_format()
        if (
            purpose == "training"
            and nn.Conv2d._conv_forward is not _ascend_conv_forward
        ):
            nn.Conv2d._conv_forward = _ascend_conv_forward

    @property
    def is_910b2c(self):
        return self.module.get_device_name(self.device.index) == "Ascend910B2C"

    @property
    def use_fused_inference(self):
        return self.purpose == "inference" and self.is_910b2c

    def optimize_fused_inference(self, module, *, options=None):
        if self.use_fused_inference:
            from .inference import optimize_fused_inference

            optimize_fused_inference(module)

    def optimize_train_loader(self, loader):
        if self.purpose == "training" and self.is_910b2c:
            from .classification import overlap_reads

            overlap_reads(getattr(loader, "loader", loader))

    def optimize_model(self, model):
        if not self.is_910b2c:
            return
        from up.tasks.det.plugins.detr.models.detr import OfficialDetr

        from .attention import optimize_padding

        # Official DETR consumes only the attention output. Keeping per-head
        # weights avoids a redundant mean without switching the FP32 kernel.
        for task in model.modules():
            if isinstance(task, OfficialDetr):
                for layer in task.detector.transformer.modules():
                    if type(layer) is nn.MultiheadAttention:
                        layer.forward = partial(
                            layer.forward, average_attn_weights=False
                        )

                if not self._allow_internal_format:
                    optimize_padding(task.detector.transformer.encoder)
                    if self.purpose == "training":
                        from .detr_decoder import optimize_decoder

                        optimize_decoder(task.detector.transformer.decoder)

        if self.use_fused_inference:
            from .inference import prepare_detection

            prepare_detection(model)
        elif self.purpose == "training":
            from .detr_train import optimize_detr_training
            from .resnet_train import optimize_resnet_training
            from .yolo_assign import optimize_assignment
            from .yolo_channels import optimize_channels

            # YOLO builds the model before its AMP check. Install its adapters
            # now and test autocast and NC1HWC0 on the actual training tensors.
            optimize_channels(model)
            if not self._allow_internal_format:
                optimize_resnet_training(model)
            optimize_detr_training(model)
            optimize_assignment(model)
        if any(
            type(m).__module__ == "up.tasks.det.plugins.pap.postprocess"
            for m in model.modules()
        ):
            from .grouped_nms import build_suppression, grouped_nms
            from .pap_roi import build_roi, roi_align
            from .proposals import rpn_proposals_aligned

            if not self._allow_internal_format and build_roi() is not None:
                self.native_ops.roi_align = roi_align
            if build_suppression() is not None:
                self.native_ops.grouped_nms = grouped_nms
                self.native_ops.rpn_proposals_aligned = rpn_proposals_aligned
            if self.purpose == "training":
                from .pap_loss import optimize_pap_loss
                from .pap_targets import build_iou, roi_targets, rpn_targets

                if not self._allow_internal_format:
                    from .pap_backbone import optimize_pap_backbone
                    from .pap_pyramid import optimize_pap_pyramid
                    from .pap_rpn import optimize_pap_rpn

                    optimize_pap_backbone(model)
                    optimize_pap_rpn(model)
                    optimize_pap_pyramid(model)
                optimize_pap_loss(model)
                if build_iou() is not None:
                    self.native_ops.rpn_targets = rpn_targets
                    self.native_ops.roi_targets = roi_targets

    @property
    def use_sparse_yolo_targets(self):
        return self.purpose == "training" and self.is_910b2c

    @property
    def yolo_kernels(self):
        if self.purpose == "training" and self.is_910b2c:
            from . import yolo_train

            return yolo_train
        return None

    def build_muon_transform(self, orthogonalize):
        kernels = self.yolo_kernels
        return kernels.MuonGraph(orthogonalize) if kernels is not None else None

    def _sync_internal_format(self):
        # Keep CANN internal format enabled only for non-deterministic AMP training.
        allow = self._amp_enabled and not self._deterministic
        self.module.config.allow_internal_format = allow
        self._allow_internal_format = allow

    def configure_amp(self, enabled):
        self._amp_enabled = bool(enabled)
        self._sync_internal_format()

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        options = dict(options or {})
        supported = {
            "enabled",
            "benchmark",
            "deterministic",
            "allow_tf32",
            "conv_allow_tf32",
        }
        if set(options) - supported or any(
            type(value) is not bool for value in options.values()
        ):
            raise ValueError("Invalid Ascend runtime.dnn option")
        if legacy_nocudnn or options.get("enabled") is False:
            raise NotImplementedError("Ascend requires CANN")
        if options.get("benchmark"):
            warnings.warn(
                "CANN selects its convolution algorithms internally",
                RuntimeWarning,
                stacklevel=2,
            )
        if "allow_tf32" in options:
            self.module.matmul.allow_hf32 = options["allow_tf32"]
        convolution = options.get("conv_allow_tf32", options.get("allow_tf32"))
        if convolution is not None:
            self.module.conv.allow_hf32 = convolution
        if "deterministic" in options:
            self.configure_determinism(options["deterministic"])

    def configure_determinism(self, enabled):
        self._deterministic = bool(enabled)
        torch.use_deterministic_algorithms(enabled, warn_only=enabled)
        self._sync_internal_format()

    def dnn_state(self):
        return {
            "npu_conv_hf32": bool(self.module.conv.allow_hf32),
            "npu_matmul_hf32": bool(self.module.matmul.allow_hf32),
            "npu_internal_format": self._allow_internal_format,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        }
