"""CUDA Graph replay for standalone YOLO26 detection on MetaX."""

from importlib.util import find_spec

import torch
from torch import nn

from up.tasks.det.plugins.yolo26.models.blocks import Concat, Conv
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP
from up.utils.general.log_helper import default_logger as logger


class BiasSiLUConv(Conv):
    """Keep the folded convolution's weight keys and fuse its output epilogue."""

    def __init__(self, source, pointwise_gemm=False):
        nn.Module.__init__(self)
        self.pointwise_gemm = pointwise_gemm
        self.conv, self.bn, self.act = source.conv, source.bn, source.act
        self.training = source.training

    def forward(self, x):
        if (
            self.training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.float32
            or torch.is_autocast_enabled()
            or torch.jit.is_tracing()
            or x.numel() == 0
        ):
            return super().forward(x)
        from . import _fusion

        conv = self.conv
        if (
            self.pointwise_gemm
            and conv.kernel_size == (1, 1)
            and conv.stride == (1, 1)
            and conv.padding == (0, 0)
            and conv.groups == 1
            and x.is_contiguous(memory_format=torch.channels_last)
            and torch.backends.cuda.matmul.allow_tf32 == torch.backends.cudnn.allow_tf32
        ):
            # An ungrouped pointwise convolution is one matrix product over
            # NHWC pixels. No im2col, padding or implicit input copy is needed.
            y = nn.functional.linear(x.permute(0, 2, 3, 1), conv.weight[:, :, 0, 0])
            y = y.permute(0, 3, 1, 2)
        else:
            y = conv._conv_forward(x, conv.weight, None)
        return _fusion.bias_silu(y, self.conv.bias)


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


def _fuse_bias_silu(network, pointwise_gemm):
    for parent in network.modules():
        for name, block in parent.named_children():
            if (
                isinstance(block, Conv)
                and not isinstance(block, BiasSiLUConv)
                and isinstance(block.bn, nn.Identity)
                and type(block.act) is nn.SiLU
                and block.conv.bias is not None
                and block.conv.weight.dtype == torch.float32
            ):
                setattr(parent, name, BiasSiLUConv(block, pointwise_gemm))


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


def optimize_yolo26(module, *, pointwise_gemm=False):
    if not isinstance(module, YOLO26ForUP) or module.task != "detect":
        return
    if not isinstance(pointwise_gemm, bool):
        raise ValueError("runtime.inference_options.pointwise_gemm must be a boolean")
    network = module.network
    if find_spec(__package__ + "._fusion") is not None:
        # Different TF32 reduction orders can move detections near a threshold.
        # Keep the convolution path by default and make GEMM an explicit choice.
        _fuse_bias_silu(network, pointwise_gemm)
    head = network.model[-1]
    head.export = True
    network.predict = GraphPrediction(network, head)
