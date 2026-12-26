"""Autograd adapters for independently compiled ROI and DCN operators."""
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.nn.modules.utils import _pair

from . import region_ops as reference
from .cpp_ops import _enabled, _extension


class _RoiAlign(Function):
    @staticmethod
    def forward(ctx, features, rois, height, width, scale, ratio, aligned):
        ctx.save_for_backward(features, rois)
        ctx.params = height, width, scale, ratio, aligned
        return _extension().roi_align(features, rois, *ctx.params, None)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        dx = _extension().roi_align(*ctx.saved_tensors, *ctx.params, gradient)
        return dx, None, None, None, None, None, None


def roi_align(features, rois, pooled_h, pooled_w, spatial_scale, sampling_ratio, pooled_mode, *, aligned):
    if not _enabled("roi_align"):
        return reference.roi_align(features, rois, pooled_h, pooled_w, spatial_scale,
                                   sampling_ratio, pooled_mode, aligned=aligned)
    if pooled_mode != "AVG":
        raise ValueError("UP RoIAlign supports AVG")
    return _RoiAlign.apply(features, rois, pooled_h, pooled_w, spatial_scale, sampling_ratio, aligned)


class _PsRoi(Function):
    @staticmethod
    def forward(ctx, feature, rois, group, scale, channels, ratio, align):
        ctx.params = group, scale, channels, ratio, align
        output, mapping = _extension().psroi(feature, rois, *ctx.params, None, None)
        ctx.save_for_backward(feature, rois, mapping)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        feature, rois, mapping = ctx.saved_tensors
        dx, _ = _extension().psroi(feature, rois, *ctx.params, gradient, mapping)
        return dx, None, None, None, None, None, None


def psroi_pool(features, rois, group_size, spatial_scale, output_dim):
    if not _enabled("psroi_pool"):
        return reference.psroi_pool(features, rois, group_size, spatial_scale, output_dim)
    return _PsRoi.apply(features, rois, group_size, spatial_scale, output_dim, 0, False)


def psroi_align(features, rois, group_size, spatial_scale, output_dim, sampling_ratio):
    if not _enabled("psroi_align"):
        return reference.psroi_align(features, rois, group_size, spatial_scale, output_dim, sampling_ratio)
    return _PsRoi.apply(features, rois, group_size, spatial_scale, output_dim, sampling_ratio, True)


class _DeformConv(Function):
    @staticmethod
    def forward(ctx, input, offset, weight, stride, pad, dilations, groups, deformable_groups):
        ctx.save_for_backward(input, offset, weight)
        ctx.params = stride, pad, dilations, groups, deformable_groups
        output, = _extension().deform_conv(input, offset, weight, *ctx.params, None, False, False, False)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        gx, go, gw = _extension().deform_conv(
            *ctx.saved_tensors, *ctx.params, gradient, *ctx.needs_input_grad[:3]
        )
        return gx, go, gw, None, None, None, None, None


def deform_conv(input, offset, weight, out_channels, kernel_size, stride, pad, dilations, groups, deformable_groups):
    if not _enabled("deform_conv"):
        return reference.deform_conv(input, offset, weight, out_channels, kernel_size, stride,
                                     pad, dilations, groups, deformable_groups)
    if weight.shape[0] != out_channels or tuple(weight.shape[-2:]) != _pair(kernel_size):
        raise ValueError("Inconsistent UP DeformConv kernel or channels")
    return _DeformConv.apply(input, offset, weight, _pair(stride), _pair(pad), _pair(dilations),
                             groups, deformable_groups)

