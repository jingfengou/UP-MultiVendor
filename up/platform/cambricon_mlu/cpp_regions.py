"""Autograd bindings for position-sensitive ROI pooling and alignment."""

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from . import region_ops as reference
from .cpp_ops import _enabled, _extension, _mlu_fp32


class _PsRoi(Function):
    @staticmethod
    def forward(ctx, feature, rois, group, scale, channels, ratio, align):
        bounds = None
        if not align:
            # Match the reference rounding at each operation before floor/ceil.
            boxes = rois[:, 1:]
            boxes = boxes.sign() * (boxes.abs() + 0.5).floor()
            start = boxes[:, :2] * scale
            step = (((boxes[:, 2:] + 1) * scale - start).clamp_min(0.1) / group)[
                :, None, :
            ]
            index = torch.arange(group, device=rois.device, dtype=rois.dtype)
            low = start[:, None, :] + index[None, :, None] * step
            bounds = (
                torch.cat((low.floor(), (low + step).ceil()), dim=-1)
                .to(torch.int32)
                .contiguous()
            )
        ctx.params = group, scale, channels, ratio, align
        output, mapping = _extension().psroi(
            feature, rois, *ctx.params, bounds, None, None
        )
        ctx.save_for_backward(feature, rois, mapping, bounds)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        feature, rois, mapping, bounds = ctx.saved_tensors
        dx, _ = _extension().psroi(
            feature, rois, *ctx.params, bounds, gradient, mapping
        )
        return dx, None, None, None, None, None, None


def psroi_pool(features, rois, group_size, spatial_scale, output_dim):
    if (
        not _enabled("psroi_pool")
        or not _mlu_fp32(features, rois)
        or features.shape[1] != output_dim * group_size**2
    ):
        return reference.psroi_pool(
            features, rois, group_size, spatial_scale, output_dim
        )
    return _PsRoi.apply(features, rois, group_size, spatial_scale, output_dim, 0, False)


def psroi_align(features, rois, group_size, spatial_scale, output_dim, sampling_ratio):
    if (
        not _enabled("psroi_align")
        or not _mlu_fp32(features, rois)
        or features.shape[1] != output_dim * group_size**2
    ):
        return reference.psroi_align(
            features, rois, group_size, spatial_scale, output_dim, sampling_ratio
        )
    return _PsRoi.apply(
        features, rois, group_size, spatial_scale, output_dim, sampling_ratio, True
    )
