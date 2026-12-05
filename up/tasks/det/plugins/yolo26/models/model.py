"""Pinned official YOLO26 model/loss as a UP dictionary-batch module."""

import random
from types import MethodType

import torch
from torch import nn

from up.runtime import get_runtime
from up.utils.general.registry_factory import MODULE_ZOO_REGISTRY

from ..utils.source_helper import load_source, sha256


def _mlu_select_topk_candidates(assigner, metrics, topk_mask=None):
    """Preserve TAL counting while using an MLU-supported scatter dtype."""
    values, indices = torch.topk(metrics, assigner.topk, dim=-1, largest=True)
    if topk_mask is None:
        topk_mask = (values.max(-1, keepdim=True).values > assigner.eps).expand_as(
            indices
        )
    indices.masked_fill_(~topk_mask, 0)
    # The reference counts up to topk (a small integer), exactly representable in FP32.
    counts = torch.zeros_like(metrics, dtype=torch.float32)
    counts.scatter_add_(-1, indices, torch.ones_like(indices, dtype=torch.float32))
    counts.masked_fill_(counts > 1, 0)
    return counts.to(metrics.dtype)


@MODULE_ZOO_REGISTRY.register("official_yolo26")
class YOLO26ForUP(nn.Module):
    """Build the official network directly, without constructing a Trainer.

    Images and targets keep official batch keys. Detection normalization happens
    once here, after the runtime transfers tensors to the selected device.
    """

    def __init__(
        self,
        source,
        package_sha256,
        task,
        recipe,
        classes,
        names,
        pretrained=None,
        pretrained_sha256=None,
        from_checkpoint=False,
    ):
        super().__init__()
        load_source(source, package_sha256)
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import (
            ClassificationModel,
            DetectionModel,
            load_checkpoint,
        )

        self.task, self.options = task, get_cfg(overrides=recipe)
        if task == "detect" and from_checkpoint:
            self.network = DetectionModel(
                recipe["model"], nc=classes, ch=3, verbose=False
            )
        elif task == "detect":
            if pretrained is None or sha256(pretrained) != pretrained_sha256:
                raise ValueError(
                    "Detection requires verified official Objects365 initialization"
                )
            weights, _ = load_checkpoint(pretrained, device="cpu")
            self.network = DetectionModel(weights.yaml, nc=classes, ch=3, verbose=False)
            if not self.network.end2end:
                raise ValueError(
                    "The official YOLO26 detection recipe requires an end-to-end head"
                )
            self.network.load(weights)
            # The official trainer always freezes fixed DFL projection parameters.
            for name, parameter in self.network.named_parameters():
                if ".dfl" in name:
                    parameter.requires_grad_(False)
        elif task == "classify":
            if pretrained is not None:
                raise ValueError(
                    "Classification recipe starts from random initialization"
                )
            self.network = ClassificationModel(
                recipe["model"], nc=classes, ch=3, verbose=False
            )
            for module in self.network.modules():
                if not self.options.pretrained and hasattr(module, "reset_parameters"):
                    module.reset_parameters()
                if isinstance(module, nn.Dropout) and self.options.dropout:
                    module.p = self.options.dropout
        else:
            raise ValueError("Expected detect or classify")
        self.network.args = self.options
        self.network.names = (
            dict(enumerate(names)) if isinstance(names, list) else names
        )
        self.network.nc = classes
        self.deploy = False

    def check_amp(self):
        """Run the pinned official AMP guard without changing global callbacks."""
        if next(self.network.parameters()).device.type == "mlu":
            return self._check_mlu_amp()
        from ultralytics.utils import callbacks
        from ultralytics.utils.checks import check_amp

        previous = callbacks.default_callbacks.copy()
        try:
            return check_amp(self.network)
        finally:
            callbacks.default_callbacks = previous

    @torch.no_grad()
    def _check_mlu_amp(self):
        """Compare actual recipe model outputs in FP32 and MLU autocast."""
        runtime = get_runtime()
        device = next(self.network.parameters()).device
        size = 256 if self.task == "detect" else int(self.options.imgsz)
        image = torch.linspace(0, 1, 3 * size * size, dtype=torch.float32)
        image = image.reshape(1, 3, size, size).to(device)
        states = [(module, module.training) for module in self.network.modules()]

        def prediction_tensors(output):
            if self.task == "classify":
                return (output[1],)
            # Check dense head values before confidence ranking or top-k ties.
            head = output[1]
            return tuple(
                head[branch][key]
                for branch in ("one2many", "one2one")
                for key in ("boxes", "scores")
            )

        self.network.eval()
        try:
            with runtime.amp.autocast(enabled=False):
                reference = prediction_tensors(self.network(image))
            with runtime.amp.autocast(enabled=True):
                mixed = prediction_tensors(self.network(image))
            if not any(tensor.dtype == torch.float16 for tensor in mixed):
                raise RuntimeError(
                    "YOLO26 MLU AMP check did not produce a FP16 head output"
                )
            for expected, actual in zip(reference, mixed, strict=True):
                if expected.device != device or actual.device != device:
                    raise RuntimeError("YOLO26 MLU AMP check received a non-MLU output")
                if (
                    not torch.isfinite(expected).all()
                    or not torch.isfinite(actual).all()
                ):
                    raise RuntimeError(
                        "YOLO26 MLU AMP check produced non-finite outputs"
                    )
                torch.testing.assert_close(
                    actual.float(), expected.float(), rtol=0.02, atol=0.02
                )
            runtime.module.synchronize()
        finally:
            for module, training in states:
                module.training = training
        return True

    def prepare_mlu_detection_loss(self):
        """Set up the assigner before the training or validation loss is evaluated."""
        network = self.network
        if getattr(network, "criterion", None) is None:
            network.criterion = network.init_criterion()
        for loss in (network.criterion.one2many, network.criterion.one2one):
            assigner = loss.assigner
            if (
                assigner.select_topk_candidates.__func__
                is not _mlu_select_topk_candidates
            ):
                assigner.select_topk_candidates = MethodType(
                    _mlu_select_topk_candidates, assigner
                )

    def forward(self, batch):
        if self.deploy:
            result = self.network(batch["image"])
            result = result[0] if isinstance(result, tuple) else result
            return (
                {"scores": result}
                if self.task == "classify"
                else {"blobs_predictions": result}
            )
        if self.task == "detect":
            # Official preprocess consumes this draw even when multi_scale is zero.
            # Nonzero multi-scale needs the exact upstream interpolation protocol.
            if self.training:
                if self.options.multi_scale:
                    raise NotImplementedError(
                        "Nonzero official multi_scale is not integrated yet"
                    )
                random.random()
                if batch["img"].device.type == "mlu":
                    self.prepare_mlu_detection_loss()
            dtype = (
                torch.float32
                if self.training
                else next(self.network.parameters()).dtype
            )
            batch["img"] = batch["img"].to(dtype=dtype) / 255
        elif not self.training:
            batch["img"] = batch["img"].to(dtype=next(self.network.parameters()).dtype)
        if self.training:
            total, components = self.network(batch)
            return {"model.loss": total.sum(), "metrics": components.detach()}
        return {"official_predictions": self.network(batch["img"])}

    def training_state(self):
        """Progressive loss weights are Python state, not model state_dict buffers."""
        criterion = getattr(self.network, "criterion", None)
        return {
            key: getattr(criterion, key)
            for key in ("updates", "o2m", "o2o", "o2m_copy")
            if hasattr(criterion, key)
        }

    def load_training_state(self, state):
        if state:
            if not hasattr(self.network, "criterion"):
                self.network.criterion = self.network.init_criterion()
            for key, value in state.items():
                setattr(self.network.criterion, key, value)


def official_model(model):
    """Find the plugin network inside UP's ModelHelper and optional DDP wrapper."""
    if hasattr(model, "module"):
        model = model.module
    matches = [module for module in model.modules() if isinstance(module, YOLO26ForUP)]
    if len(matches) != 1:
        raise ValueError("Expected one registered YOLO26 adapter")
    return matches[0]
