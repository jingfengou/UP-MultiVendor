"""Connect the YOLO26s network and loss to UP's dictionary batches."""

import random
from types import SimpleNamespace

import torch
from torch import nn

from up.runtime import get_runtime
from up.utils.general.registry_factory import MODULE_ZOO_REGISTRY

from ..utils.source_helper import load_source, sha256
from .loss import build_detection_loss
from .network import YOLO26Network


@MODULE_ZOO_REGISTRY.register("official_yolo26")
class YOLO26ForUP(nn.Module):
    """Normalize detection images after the runtime moves the batch to the device."""

    def __init__(
        self,
        source=None,
        package_sha256=None,
        *,
        task,
        recipe,
        classes,
        names,
        pretrained=None,
        pretrained_sha256=None,
        from_checkpoint=False,
    ):
        super().__init__()
        expected = {"detect": "yolo26s.yaml", "classify": "yolo26s-cls.yaml"}
        if task not in expected or recipe["model"] != expected[task]:
            raise ValueError("Expected the YOLO26s detection or classification recipe")
        self.task, self.options = task, SimpleNamespace(**recipe)
        if task == "detect" and from_checkpoint:
            self.network = YOLO26Network(task, classes)
        elif task == "detect":
            if pretrained is None or sha256(pretrained) != pretrained_sha256:
                raise ValueError(
                    "Detection requires verified official Objects365 initialization"
                )
            load_source(source, package_sha256)
            from ultralytics.nn.tasks import load_checkpoint

            weights, _ = load_checkpoint(pretrained, device="cpu")
            self.network = YOLO26Network(task, classes, weights.yaml)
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
            self.network = YOLO26Network(task, classes)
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

    def fuse_conv_bn(self):
        """Fold inference-time Conv-BN pairs after checkpoint loading."""
        if self.training:
            raise RuntimeError("Conv-BN fusion requires evaluation mode")
        return self.network.fuse_conv_bn()

    @torch.no_grad()
    def check_amp(self):
        """Check the recipe model with the selected runtime's autocast."""
        amp = get_runtime().amp
        device = next(self.network.parameters()).device
        size = 256 if self.task == "detect" else int(self.options.imgsz)
        image = torch.linspace(0, 1, 3 * size * size, dtype=torch.float32)
        image = image.reshape(1, 3, size, size).to(device)
        training_states = [
            (module, module.training) for module in self.network.modules()
        ]

        def prediction_tensors(output):
            if self.task == "classify":
                return ((output[1], 0.02),)
            # Box distances are expressed in feature-grid cells. Measure class
            # error in probability space, where scores are used by the head.
            return tuple(
                pair
                for branch in ("one2many", "one2one")
                for pair in (
                    (output[1][branch]["boxes"], 0.25),
                    (output[1][branch]["scores"].sigmoid(), 0.02),
                )
            )

        self.network.eval()
        try:
            with amp.autocast(enabled=False):
                reference = prediction_tensors(self.network(image))
            with amp.autocast(enabled=True):
                mixed = prediction_tensors(self.network(image))
            if not any(tensor.dtype == torch.float16 for tensor, _ in mixed):
                raise RuntimeError("YOLO26 AMP check did not produce FP16 output")
            for (expected, atol), (actual, _) in zip(reference, mixed, strict=True):
                torch.testing.assert_close(
                    actual.float(), expected.float(), rtol=0.02, atol=atol
                )
        finally:
            for module, training in training_states:
                module.training = training
        return True

    def prepare_criterion(self):
        network = self.network
        if getattr(network, "criterion", None) is None:
            network.criterion = (
                build_detection_loss(
                    network, sparse=get_runtime().use_sparse_yolo_targets
                )
                if self.task == "detect"
                else network.init_criterion()
            )

    @staticmethod
    def normalize_image(image, dtype):
        return image.to(dtype=dtype) / 255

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
            dtype = (
                torch.float32
                if self.training
                else next(self.network.parameters()).dtype
            )
            batch["img"] = self.normalize_image(batch["img"], dtype)
        elif not self.training:
            batch["img"] = batch["img"].to(dtype=next(self.network.parameters()).dtype)
        if self.training:
            self.prepare_criterion()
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
            self.prepare_criterion()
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
