"""ROI and deformable convolution adapters for the UP MLU backend."""

from importlib.util import find_spec

import torch
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d
from torchvision.ops import roi_align as tv_roi_align

from up.platform.cambricon_mlu.runtime import _tested_mlu_version

if _tested_mlu_version and find_spec(__package__ + "._roi_align") is not None:
    from . import _roi_align
else:
    _roi_align = None


class _SplitRoIAlign(torch.autograd.Function):
    """Adaptive FP32 pooling for large aligned RoI batches."""

    @staticmethod
    def forward(ctx, features, rois, height, width, scale, ratio, aligned):
        ctx.save_for_backward(rois)
        ctx.options = (scale, height, width, *features.shape, ratio, aligned)
        if (
            aligned
            and hasattr(_roi_align, "forward")
            and features.shape[1] == 256
            and features.shape[0] <= 64
            and max(features.shape[2:]) <= 256
            and len(rois) <= 65536
        ):
            return _roi_align.forward(features, rois, scale)
        return torch.cat(
            [
                tv_roi_align(features, part, (height, width), scale, ratio, aligned)
                for part in rois.split(1024)
            ],
            dim=0,
        )

    @staticmethod
    def backward(ctx, grad):
        (rois,) = ctx.saved_tensors
        scale, _, _, batch, channels, height, width, _, aligned = ctx.options
        if (
            _roi_align is not None
            and aligned
            and channels == 256
            and batch <= 64
            and max(height, width) <= 256
            and len(rois) <= 65536
        ):
            dx = _roi_align.backward(grad, rois, batch, height, width, scale)
        else:
            dx = torch.ops.torchvision._roi_align_backward(
                grad.contiguous(), rois, *ctx.options
            )
        return dx, None, None, None, None, None, None


def roi_align(
    features,
    rois,
    pooled_h,
    pooled_w,
    spatial_scale,
    sampling_ratio,
    pooled_mode,
    *,
    aligned,
):
    if pooled_mode != "AVG":
        raise ValueError("UP RoIAlign supports AVG")
    rois = rois.detach().to(features).contiguous()
    if (
        _tested_mlu_version
        and features.device.type == "mlu"
        and features.dtype == torch.float32
        and features.shape[0] > 1
        and len(rois) > 256
        and pooled_h == pooled_w == 7
        and sampling_ratio == 0
        and torch.is_grad_enabled()
        and features.requires_grad
    ):
        return _SplitRoIAlign.apply(
            features.contiguous(memory_format=torch.channels_last),
            rois,
            pooled_h,
            pooled_w,
            spatial_scale,
            sampling_ratio,
            aligned,
        )
    return tv_roi_align(
        features.contiguous(),
        rois,
        (pooled_h, pooled_w),
        spatial_scale,
        sampling_ratio,
        aligned,
    )


def deform_conv(
    input,
    offset,
    weight,
    out_channels,
    kernel_size,
    stride,
    pad,
    dilations,
    groups,
    deformable_groups,
):
    kh, kw = _pair(kernel_size)
    if (
        weight.shape[0] != out_channels
        or tuple(weight.shape[-2:]) != (kh, kw)
        or weight.shape[1] * groups != input.shape[1]
        or offset.shape[1] != 2 * deformable_groups * kh * kw
    ):
        raise ValueError("Inconsistent UP DeformConv kernel, groups or channels")
    return deform_conv2d(
        input.contiguous(),
        offset.contiguous(),
        weight.contiguous(),
        stride=_pair(stride),
        padding=_pair(pad),
        dilation=_pair(dilations),
    )


def _positions(features, roi, group, channels, scale, rounded):
    box = roi[1:]
    if rounded:
        box = box.sign() * (box.abs() + 0.5).floor()
    start = box[:2] * scale
    end = (box[2:] + 1) * scale
    extent = (end - start).clamp_min(0.1)
    steps = torch.arange(group, device=features.device, dtype=box.dtype)
    x = start[0] + steps * (extent[0] / group)
    y = start[1] + steps * (extent[1] / group)
    # Flatten in channel-major, then group-row-major order.
    position_channels = torch.arange(channels * group * group, device=features.device)
    source = features[roi[:1].long(), position_channels].view(
        channels, group, group, *features.shape[-2:]
    )
    return source, x, y, extent / group


def _empty(features, channels, group):
    return features.reshape(-1)[:0].view(0, channels, group, group)


def psroi_pool(features, rois, group_size, spatial_scale, output_dim):
    """UP position-sensitive average pooling with round-away-from-zero ROIs."""
    if not rois.shape[0]:
        return _empty(features, output_dim, group_size)
    height, width = features.shape[-2:]
    xx = torch.arange(width, device=features.device)
    yy = torch.arange(height, device=features.device)
    pooled = []
    for roi in rois.detach().to(features):
        source, x, y, size = _positions(
            features, roi, group_size, output_dim, spatial_scale, True
        )
        xm = (xx >= x[:, None].floor()) & (xx < (x[:, None] + size[0]).ceil())
        ym = (yy >= y[:, None].floor()) & (yy < (y[:, None] + size[1]).ceil())
        mask = ym[:, None, :, None] & xm[None, :, None, :]
        pooled.append(
            source.masked_fill(~mask, 0).sum((-2, -1)) / mask.sum((-2, -1)).clamp_min(1)
        )
    return torch.stack(pooled)


def _bilinear(source, x, y):
    height, width = source.shape[-2:]
    outside = (x < -1) | (x > width) | (y < -1) | (y > height)
    x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
    x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clamp_max(width - 1), (y0 + 1).clamp_max(height - 1)
    wx, wy = x - x0, y - y0
    flat = source.flatten(-2)

    def indices(xi, yi):
        return (yi * width + xi).expand(*flat.shape[:-1], -1)

    values = (
        (1 - wx) * (1 - wy) * flat.gather(-1, indices(x0, y0))
        + wx * (1 - wy) * flat.gather(-1, indices(x1, y0))
        + (1 - wx) * wy * flat.gather(-1, indices(x0, y1))
        + wx * wy * flat.gather(-1, indices(x1, y1))
    )
    return values.masked_fill(outside, 0)


def psroi_align(features, rois, group_size, spatial_scale, output_dim, sampling_ratio):
    """UP PSRoIAlign samples each position's channel and keeps its first maximum."""
    if not rois.shape[0]:
        return _empty(features, output_dim, group_size)
    pooled = []
    for roi in rois.detach().to(features):
        source, x, y, size = _positions(
            features, roi, group_size, output_dim, spatial_scale, False
        )
        if sampling_ratio > 0:
            nx = ny = sampling_ratio
        else:
            # Only two grid dimensions are read by the host. Samples and gradients stay on device.
            nx, ny = size.ceil().clamp_min(1).int().tolist()
        px = (
            (torch.arange(nx, device=features.device, dtype=roi.dtype) + 0.5) / nx
        ) * size[0]
        py = (
            (torch.arange(ny, device=features.device, dtype=roi.dtype) + 0.5) / ny
        ) * size[1]
        x = (x[None, :, None, None] + px[None, None, None, :]).expand(
            group_size, group_size, ny, nx
        )
        y = (y[:, None, None, None] + py[None, None, :, None]).expand_as(x)
        values = _bilinear(source, x.flatten(-2), y.flatten(-2))
        pooled.append(
            values.max(-1).values.clamp_min(
                -1e10 if features.dtype != torch.float16 else -float("inf")
            )
        )
    return torch.stack(pooled)
