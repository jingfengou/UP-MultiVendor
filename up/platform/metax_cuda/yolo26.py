"""CUDA Graph replay for standalone YOLO26 detection on MetaX."""

import torch
from torch import nn

from up.tasks.det.plugins.yolo26.models.blocks import Concat
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP
from up.utils.general.log_helper import default_logger as logger


def normalize_image(image, dtype):
    if (
        image.is_cuda
        and image.dtype == torch.uint8
        and dtype == torch.float32
        and (
            image.is_contiguous()
            or image.is_contiguous(memory_format=torch.channels_last)
        )
        and 0 < image.numel() < 2**31
        and image.numel() % 4 == image.storage_offset() % 4 == 0
        and not torch.jit.is_tracing()
    ):
        from . import _fusion

        return _fusion.normalize_u8(image)
    return YOLO26ForUP.normalize_image(image, dtype)


class _NearestCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip):
        from . import _fusion

        ctx.shape = x.shape
        return _fusion.upsample_cat(x, skip)

    @staticmethod
    def backward(ctx, dy):
        first = ctx.shape[1]
        # Use PyTorch's original accumulation order for the four input gradients.
        dx = torch.ops.aten.upsample_nearest2d_backward.default(
            dy[:, :first], dy.shape[2:], ctx.shape, 2.0, 2.0
        )
        return dx, dy[:, first:]


class UpsampleConcat(nn.Module):
    def __init__(self, upsample):
        super().__init__()
        self.upsample = upsample

    def forward(self, inputs):
        x, skip = inputs
        if (
            x.is_cuda
            and x.dtype == skip.dtype
            and x.dtype in (torch.float16, torch.float32)
            and x.is_contiguous(memory_format=torch.channels_last)
            and skip.is_contiguous(memory_format=torch.channels_last)
            and x.shape[1] % 8 == skip.shape[1] % 8 == 0
            and x.storage_offset() % 8 == skip.storage_offset() % 8 == 0
            and 0 < 4 * x.numel() + skip.numel() < 2**31
            and not torch.jit.is_tracing()
        ):
            return _NearestCat.apply(x, skip)
        return torch.cat((self.upsample(x), skip), dim=1)


def optimize_yolo_model(model, training):
    for module in model.modules():
        if isinstance(module, YOLO26ForUP) and module.task == "detect":
            module.normalize_image = normalize_image
            network = module.network
            for i, sources in network.sources.items():
                upsample = network.model[i - 1]
                if (
                    len(sources) == 2
                    and sources[0] == -1
                    and i - 1 not in network.saved_layers
                    and type(upsample) is nn.Upsample
                    and upsample.mode == "nearest"
                    and upsample.scale_factor == 2
                    and type(network.model[i]) is Concat
                ):
                    network.model[i - 1] = nn.Identity()
                    network.model[i] = UpsampleConcat(upsample)
            if not training:
                continue
            for act in module.network.modules():
                if type(act) is nn.SiLU:
                    # In-place SiLU makes autograd clone the pre-activation.
                    act.inplace = False


class GraphPrediction:
    def __init__(self, network, head):
        self.network = network
        self.head = head
        self.predict = network.predict
        self.capture_attempted = False
        self.graph = None

    def __call__(self, image):
        if (
            self.network.training
            or torch.is_grad_enabled()
            or not image.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            return self.predict(image)
        if not self.capture_attempted:
            self.capture_attempted = True
            try:
                self.capture(image)
            except RuntimeError as error:
                logger.warning("MetaX YOLO26 CUDA Graph capture failed: %s", error)
        if self.graph is None or self.signature(image) != self.signature(self.input):
            return self.predict(image)
        self.input.copy_(image)
        self.graph.replay()
        return self.output.clone()

    @staticmethod
    def signature(image):
        return image.shape, image.stride(), image.dtype, image.device

    def capture(self, image):
        self.input = image.clone(memory_format=torch.preserve_format)
        stream = torch.cuda.Stream(device=image.device)
        current = torch.cuda.current_stream(image.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.predict(self.input)
        current.wait_stream(stream)
        # Keep the captured shape's anchors alive when an eager batch changes them.
        self.anchors = self.head.anchors, self.head.strides
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self.predict(self.input)
        self.graph = graph


def optimize_yolo26(module):
    if not isinstance(module, YOLO26ForUP) or module.task != "detect":
        return
    network = module.network
    head = network.model[-1]
    head.export = True
    network.predict = GraphPrediction(network, head)
