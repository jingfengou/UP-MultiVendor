"""Ascend 910B2C inference specializations for loaded, evaluation-only models."""

from functools import partial
from itertools import pairwise

import torch
from torch import nn

from up.models.backbones.resnet import ResNet
from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d as DetrBN
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP
from up.utils.general.log_helper import default_logger as logger
from up.utils.model.bn_helper import FrozenBatchNorm2d


class _Replay:
    """Replay a single fixed batch. Other input layouts use the original kernels."""

    def __init__(self, module, run, head=None):
        self.module = module
        self.run = run
        self.head = head
        self.graph = None
        self.tried = False

    def _capture(self, x):
        stream = torch.npu.Stream(device=x.device)
        self.input = x.clone(memory_format=torch.preserve_format)
        stream.wait_stream(torch.npu.current_stream(x.device))
        with torch.npu.stream(stream):
            for _ in range(3):
                self.run(self.input)
        torch.npu.current_stream(x.device).wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            self.output = self.run(self.input)
        if self.head is not None:
            # A different grid can replace the head's cached tensors after capture.
            self.grid = self.head.anchors, self.head.strides
        self.graph = graph

    def __call__(self, x):
        if (
            x.device.type != "npu"
            or self.module.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
        ):
            return self.run(x)
        if not self.tried:
            self.tried = True
            try:
                self._capture(x)
            except RuntimeError as error:
                logger.warning("NPU capture failed, running eagerly: %s", error)
        if (
            self.graph is None
            or x.device != self.input.device
            or x.dtype != self.input.dtype
            or x.shape != self.input.shape
            or x.stride() != self.input.stride()
        ):
            return self.run(x)
        self.input.copy_(x)
        self.graph.replay()
        # The caller can retain predictions across replays.
        return self.output.clone()


def _nearest2x(layer, image):
    if (
        image.device.type != "npu"
        or image.ndim != 4
        or not image.is_contiguous()
        or image.dtype != torch.float32
        or torch.is_grad_enabled()
    ):
        return nn.Upsample.forward(layer, image)
    n, c, h, w = image.shape
    return (
        image.view(n, c, h, 1, w, 1)
        .expand(n, c, h, 2, w, 2)
        .reshape(n, c, 2 * h, 2 * w)
    )


def optimize_fused_inference(module):
    """The caller has already loaded the checkpoint and fused trainable BN."""
    forward = module.forward
    if isinstance(module, ResNet) and list(module.out_layers) == [4]:

        def features(image):
            return forward({"image": image})["features"][0]

        from .packed_resnet import prepare_classifier

        module._feature_graph = _Replay(module, prepare_classifier(module, features))

        def classify(batch):
            return {
                "features": [module._feature_graph(batch["image"])],
                "strides": module.get_outstrides(),
            }

        module.forward = classify
    elif isinstance(module, YOLO26ForUP) and module.task == "detect":
        head = module.network.model[-1]
        if not head.end2end:
            return
        head.export = True
        for layer in module.network.modules():
            if (
                type(layer) is nn.Upsample
                and layer.mode == "nearest"
                and layer.scale_factor == 2.0
                and not layer.recompute_scale_factor
            ):
                layer.forward = partial(_nearest2x, layer)

        def predictions(image):
            return forward({"img": image})["official_predictions"]

        from .packed_yolo import prepare_yolo

        run, graph_head = prepare_yolo(module, predictions)
        module._predict_graph = _Replay(module, run, graph_head)

        def detect(batch):
            if (
                module.training
                or module.deploy
                or (graph_head is not head and not torch.npu.conv.allow_hf32)
            ):
                return forward(batch)
            image = batch["img"]
            if graph_head is not head:
                if (
                    image.ndim != 4
                    or image.dtype != torch.uint8
                    or image.shape != (8, 3, 640, 640)
                ):
                    return forward(batch)
                image = image.permute(0, 2, 3, 1)
            return {"official_predictions": module._predict_graph(image)}

        module.forward = detect


def _identity(x):
    return x


@torch.no_grad()
def _fold_frozen(body, incompatible_keys):
    # Preserve all state_dict keys. A second load recomputes both tensors.
    for block in body.modules():
        for (name, conv), (key, bn) in pairwise(block.named_children()):
            if type(conv) is not nn.Conv2d or type(bn) not in (
                DetrBN,
                FrozenBatchNorm2d,
            ):
                continue
            if (name, key) not in {
                ("conv1", "bn1"),
                ("conv2", "bn2"),
                ("conv3", "bn3"),
                ("0", "1"),
            }:
                continue
            eps = 1e-5 if type(bn) is DetrBN else bn.eps
            scale = bn.weight * (bn.running_var + eps).rsqrt()
            bias = bn.bias - bn.running_mean * scale
            if conv.bias is not None:
                bias = bias + conv.bias * scale
            weight = conv.weight * scale[:, None, None, None]
            conv.forward = partial(conv._conv_forward, weight=weight, bias=bias)
            bn.forward = _identity


def prepare_detection(model):
    for module in model.modules():
        if isinstance(module, OfficialDetr):
            body = module.detector.backbone[0].body
        elif isinstance(module, ResNet) and list(module.out_layers) == [1, 2, 3, 4]:
            body = module
        else:
            continue
        body.register_load_state_dict_post_hook(_fold_frozen)
        if isinstance(module, OfficialDetr):
            from .packed_detr import pack_detector

            body.register_load_state_dict_post_hook(pack_detector)
