"""MLU590 evaluation kernels for UP's packaged classification and detection models."""

from functools import partial
from itertools import pairwise

import torch
from torch import nn

from up.models.backbones.resnet import ResNet
from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP
from up.utils.general.log_helper import default_logger as logger


class _Graph:
    """Replay a single static input shape. Tail and dynamic batches run eagerly."""

    def __init__(self, module, predict, head=None):
        self.head = head
        self.module = module
        self.predict = predict
        self.tried = False
        self.graph = None

    def _capture(self, image):
        from torch_mlu.mlu.graphs import MLUGraph, graph

        stream = torch.mlu.Stream(device=image.device)
        current = torch.mlu.current_stream(image.device)
        self.image = image.clone(memory_format=torch.preserve_format)
        stream.wait_stream(current)
        with torch.mlu.stream(stream):
            for _ in range(3):
                self.predict(self.image)
        current.wait_stream(stream)
        captured = MLUGraph()
        with graph(captured, stream=stream):
            self.output = self.predict(self.image)
        if self.head is not None:
            # Tail batches can rebuild anchors. Graph addresses must stay alive.
            self.anchors = self.head.anchors, self.head.strides
        self.graph = captured

    def __call__(self, image):
        if (
            self.module.training
            or torch.is_grad_enabled()
            or image.device.type != "mlu"
            or torch.is_autocast_enabled("mlu")
        ):
            return self.predict(image)
        if not self.tried:
            self.tried = True
            try:
                self._capture(image)
            except RuntimeError as error:
                logger.warning(
                    "MLU graph capture failed, using eager execution: %s", error
                )
        if (
            self.graph is None
            or image.device != self.image.device
            or image.dtype != self.image.dtype
            or image.shape != self.image.shape
            or image.stride() != self.image.stride()
        ):
            return self.predict(image)
        self.image.copy_(image)
        self.graph.replay()
        # Do not let the next replay overwrite an earlier caller's predictions.
        return self.output.clone()


def optimize_fused_inference(module):
    """Called only after loading the checkpoint and folding Conv-BN pairs."""
    if isinstance(module, ResNet) and list(module.out_layers) == [4]:
        module.to(memory_format=torch.channels_last)
        forward = module.forward

        def features(image):
            return forward({"image": image})["features"][0]

        module._feature_graph = _Graph(module, features)

        def resnet(batch):
            return {
                "features": [module._feature_graph(batch["image"])],
                "strides": module.get_outstrides(),
            }

        module.forward = resnet
    elif isinstance(module, YOLO26ForUP) and module.task == "detect":
        network = module.network
        head = network.model[-1]
        head.export = True
        forward = module.forward

        def predictions(image):
            return forward({"img": image})["official_predictions"]

        module._predict_graph = _Graph(module, predictions, head)

        def detect(batch):
            if module.training or module.deploy:
                return forward(batch)
            return {"official_predictions": module._predict_graph(batch["img"])}

        module.forward = detect


def _identity(x):
    return x


@torch.no_grad()
def _fold_frozen_bn(body, incompatible_keys):
    # Keep the original state keys. Loading either a UP or an original DETR
    # checkpoint refreshes the folded weights via this same post-load hook.
    for parent in body.modules():
        for (name, conv), (key, bn) in pairwise(parent.named_children()):
            if type(conv) is not nn.Conv2d or type(bn) is not FrozenBatchNorm2d:
                continue
            if (name, key) not in {
                ("conv1", "bn1"),
                ("conv2", "bn2"),
                ("conv3", "bn3"),
                ("0", "1"),
            }:
                continue
            scale = bn.weight * (bn.running_var + 1e-5).rsqrt()
            bias = bn.bias - bn.running_mean * scale
            if conv.bias is not None:
                bias = bias + conv.bias * scale
            weight = conv.weight * scale[:, None, None, None]
            conv.forward = partial(conv._conv_forward, weight=weight, bias=bias)
            bn.forward = _identity


def prepare_detr_inference(model):
    for module in model.modules():
        if isinstance(module, OfficialDetr):
            body = module.detector.backbone[0].body
            body.register_load_state_dict_post_hook(_fold_frozen_bn)
