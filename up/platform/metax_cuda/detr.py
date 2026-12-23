"""C500 DETR batches and ResNet-50 epilogues."""

import multiprocessing
import os
import warnings

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models.resnet import Bottleneck

from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.tasks.det.plugins.detr.official.data import transforms as T
from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher
from up.tasks.det.plugins.detr.official.misc import NestedTensor

from . import _fusion
from .attention import PaddedSelfAttention, optimize_padding
from .matching import DecoderMatcher


class _DetrBatch:
    def __init__(self, transform, normalize, device):
        self.transform = transform
        # Evaluate the actual CPU transform for every possible uint8 value.
        # This preserves the rounding of ToTensor, subtraction and division.
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
        table, _ = normalize(Image.fromarray(ramp.repeat(3, axis=2)), None)
        self.lut = table.reshape(3, 256).contiguous().to(device)

    @staticmethod
    def worker_view(dataset):
        # Avoid pickling the entire COCO graph for each spawned worker.
        if os.name != "posix" or multiprocessing.get_start_method() != "spawn":
            return None

        from .worker_index import CocoDetection, WorkerDetection

        if type(dataset) is not CocoDetection or not dataset.ids:
            return None
        try:
            return WorkerDetection(dataset)
        except OSError as exc:
            warnings.warn(
                f"COCO worker index unavailable, using the full dataset: {exc}"
            )
            return None

    def prepare(self, image):
        resized, _ = self.transform(image, None)
        return np.asarray(resized)

    @staticmethod
    def pack(images):
        sizes = [im.shape[:2] for im in images]
        rgb = np.concatenate([im.reshape(-1) for im in images])
        return torch.from_numpy(rgb), sizes

    @staticmethod
    def collate_train(items):
        # This static method runs in CPU workers. No CUDA state is serialized.
        packed = _DetrBatch.pack([np.asarray(image) for image, _ in items])
        encoded = []
        for image, target in items:
            # Same target math as official Normalize, after all augmentations.
            if "boxes" in target:
                w, h = image.size
                boxes = T.box_xyxy_to_cxcywh(target["boxes"])
                scale = torch.tensor([w, h, w, h], dtype=torch.float32)
                target = {**target, "boxes": boxes / scale}
            encoded.append(target)
        return packed, tuple(encoded)

    def unpack(self, packed):
        data, sizes = packed
        results = _fusion.detr_batch(data.to(self.lut.device), self.lut, sizes)
        return NestedTensor(*results)

    def collate(self, images):
        return self.unpack(self.pack(images))


def build_detr_batch(transform, device, *, training=False):
    # Only replace the last pixel-wise transform of the official pipeline.
    if (
        torch.get_default_dtype() != torch.float32
        or type(transform) is not T.Compose
        or len(transform.transforms) != (3 if training else 2)
        or not hasattr(_fusion, "detr_batch")
    ):
        return None
    *ops, normalize = transform.transforms
    expected = (
        [T.RandomHorizontalFlip, T.RandomSelect] if training else [T.RandomResize]
    )
    if (
        [type(op) for op in ops] == expected
        and type(normalize) is T.Compose
        and [type(op) for op in normalize.transforms] == [T.ToTensor, T.Normalize]
    ):
        return _DetrBatch(T.Compose(ops), normalize, device)
    return None


class _AffineRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bias, skip, skip_scale, skip_bias):
        y = _fusion.affine_relu(x, scale, bias, skip, skip_scale, skip_bias)
        ctx.residual = skip is not None
        ctx.save_for_backward(y, scale, skip_scale)
        return y

    @staticmethod
    def backward(ctx, dy):
        y, scale, skip_scale = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad = torch.where(y <= 0, 0.0, dy)
            dx = grad * scale
            ds = grad if skip_scale is None else grad * skip_scale
            if not ctx.residual:
                ds = None
        else:
            fmt = torch.contiguous_format if y.is_contiguous() else torch.channels_last
            dx, ds = _fusion.affine_relu_backward(
                dy.contiguous(memory_format=fmt), y, scale, ctx.residual, skip_scale
            )
        return dx, None, None, ds, None, None


def _coefficients(bn):
    # Use the same operations as FrozenBatchNorm2d, including the rsqrt rounding.
    scale = bn.weight * (bn.running_var + 1e-5).rsqrt()
    bias = bn.bias - bn.running_mean * scale
    return scale.view(1, -1, 1, 1), bias.view(1, -1, 1, 1)


def _activate(x, bn, skip=None, projection=None):
    scale, bias = _coefficients(bn)
    ss, sb = (None, None) if projection is None else _coefficients(projection)
    if not x.is_contiguous() and not x.is_contiguous(memory_format=torch.channels_last):
        return _eager(x, scale, bias, skip, ss, sb)
    if skip is not None and x.stride() != skip.stride():
        return _eager(x, scale, bias, skip, ss, sb)
    if torch.is_grad_enabled() and (
        x.requires_grad or (skip is not None and skip.requires_grad)
    ):
        return _AffineRelu.apply(x, scale, bias, skip, ss, sb)
    return _fusion.affine_relu(x, scale, bias, skip, ss, sb)


def _eager(x, scale, bias, skip, ss, sb):
    out = x * scale + bias
    if skip is not None:
        out += skip if ss is None else skip * ss + sb
    return out.relu_()


class FrozenBatchNormStem(FrozenBatchNorm2d):
    """Consume the stem ReLU and max pool without allocating their intermediates."""

    def __init__(self, norm, relu, pool):
        nn.Module.__init__(self)
        for name, tensor in norm.named_buffers():
            self.register_buffer(name, tensor)
        self.relu, self.pool = relu, pool
        self.training = norm.training

    def forward(self, x):
        if (
            x.is_cuda
            and x.dtype == torch.float32
            and x.is_contiguous(memory_format=torch.channels_last)
            and x.shape[1] == 64
            and 0 < x.numel() < 2**31
            and x.storage_offset() % 4 == 0
            and not (torch.is_grad_enabled() and x.requires_grad)
            and not torch.is_autocast_enabled()
            and not torch.jit.is_tracing()
        ):
            return _fusion.stem_pool(x, *_coefficients(self))
        return self.pool(self.relu(super().forward(x)))


class FrozenBottleneck(Bottleneck):
    """Reuse the initialized children, preserving all parameter and buffer keys."""

    def __init__(self, block):
        nn.Module.__init__(self)
        for name, child in block.named_children():
            self.add_module(name, child)
        self.downsample = block.downsample
        self.stride = block.stride
        self.training = block.training

    def forward(self, x):
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or torch.is_autocast_enabled()
            or torch.jit.is_tracing()
            or x.numel() == 0
        ):
            return super().forward(x)
        y = _activate(self.conv1(x), self.bn1)
        y = _activate(self.conv2(y), self.bn2)
        y = self.conv3(y)
        if self.downsample is None:
            return _activate(y, self.bn3, x)
        return _activate(y, self.bn3, self.downsample[0](x), self.downsample[1])


def _skip_attention_average(module, args, kwargs):
    # Official DETR consumes only attn_output. Keep the same baddbmm, mask,
    # softmax and dropout implementation, skipping just the unused head mean.
    if len(args) < 7:
        kwargs.setdefault("average_attn_weights", False)
    return args, kwargs


def optimize_detr(model):
    for module in model.modules():
        if not isinstance(module, OfficialDetr):
            continue
        optimize_padding(module.detector.transformer)
        m = module.criterion.matcher
        if type(m) is HungarianMatcher and hasattr(_fusion, "matching_cost"):
            module.criterion.matcher = DecoderMatcher(
                m.cost_class, m.cost_bbox, m.cost_giou
            ).train(m.training)
        for attention in module.detector.transformer.modules():
            if type(attention) in (nn.MultiheadAttention, PaddedSelfAttention):
                attention.register_forward_pre_hook(
                    _skip_attention_average, with_kwargs=True
                )
        body = module.detector.backbone[0].body
        pool = body.maxpool
        if (
            type(body.bn1) is FrozenBatchNorm2d
            and type(body.relu) is nn.ReLU
            and type(pool) is nn.MaxPool2d
            and (pool.kernel_size, pool.stride, pool.padding, pool.dilation)
            == (3, 2, 1, 1)
            and not pool.return_indices
            and not pool.ceil_mode
        ):
            body.bn1 = FrozenBatchNormStem(body.bn1, body.relu, pool)
            body.relu, body.maxpool = nn.Identity(), nn.Identity()
        for layer in (body.layer1, body.layer2, body.layer3, body.layer4):
            for i, block in enumerate(layer):
                if type(block) is not Bottleneck:
                    continue
                norms = [block.bn1, block.bn2, block.bn3]
                if block.downsample is not None:
                    if len(block.downsample) != 2:
                        continue
                    norms.append(block.downsample[1])
                if all(type(bn) is FrozenBatchNorm2d for bn in norms):
                    layer[i] = FrozenBottleneck(block)
