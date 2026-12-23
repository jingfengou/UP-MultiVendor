"""C500 bindings to UP kernels compiled by MACA cuBridge.

Build with UP_BUILD_PLATFORM=metax_cuda in a matching MACA PyTorch environment.
The source in up/extensions/csrc is shared; the binary is this package's _C,
never NVIDIA's up.extensions._C. Original Python wrappers retain autograd,
saved tensors, coordinate rules and ONNX symbols. Missing builds fail explicitly.

Method contracts and the NVIDIA reference locations are in native.NativeOps.
ResNet50 uses vendor Torch convolution/BN, not these specialized UP operators.
"""

from functools import cached_property
from importlib.util import find_spec

import torch
from torch.autograd import Function

from up.platform.native import NativeOps as Contract
from up.utils.general.global_flag import ALIGNED_FLAG

from .nms import nms as continuous_nms


def load_binary():
    from torch import _utils_internal

    from up.extensions.ext import import_binary

    if not getattr(_utils_internal, "USE_MACA", False):
        raise RuntimeError("MetaX native kernels require MACA PyTorch")
    return import_binary(
        "metax_cuda", "up.platform.metax_cuda._C", nms_kernels=("continuous_mask",)
    )


if find_spec(__package__ + "._pap_rank") is not None:
    from . import _pap_rank
else:
    _pap_rank = None


if find_spec(__package__ + "._fpn") is not None:
    from . import _fpn
else:
    _fpn = None


class _FrozenLateral(Function):
    @staticmethod
    def forward(ctx, layer, x, weight, bias):
        ctx.save_for_backward(x)
        return layer(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        dw = _fpn.lateral_weight_grad(x, grad)
        db = grad.sum((0, 2, 3)) if ctx.needs_input_grad[3] else None
        return None, None, dw, db


class _PyramidConv(Function):
    @staticmethod
    def forward(ctx, layer, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return layer(x)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        if torch.is_grad_enabled():
            dx = torch.nn.grad.conv2d_input(x.shape, weight, grad, padding=1)
            dw = torch.nn.grad.conv2d_weight(x, weight.shape, grad, padding=1)
        else:
            dx, dw = _fpn.pyramid_backward(x, weight, grad)
        db = grad.sum((0, 2, 3)) if ctx.needs_input_grad[3] else None
        return None, dx, dw, db


def _pyramid_conv(layer, x):
    # Only the measured FP32 paths on P2 and P3 use specialized gradients.
    if (
        type(layer) is not torch.nn.Conv2d
        or not layer.weight.requires_grad
        or x.dtype != torch.float32
        or torch.is_autocast_enabled()
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32
        or layer.stride != (1, 1)
        or layer.groups != 1
        or x.shape not in ((16, 256, 128, 128), (16, 256, 64, 64))
    ):
        return layer(x)
    if (
        not x.requires_grad
        and x.shape[-1] == 128
        and x.is_contiguous(memory_format=torch.channels_last)
        and layer.weight.shape == (256, 256, 1, 1)
        and layer.padding == (0, 0)
    ):
        return _FrozenLateral.apply(layer, x, layer.weight, layer.bias)
    if (
        x.requires_grad
        and layer.weight.shape == (256, 256, 3, 3)
        and layer.padding == layer.dilation == (1, 1)
        and layer.padding_mode == "zeros"
    ):
        return _PyramidConv.apply(layer, x, layer.weight, layer.bias)
    return layer(x)


class NativeOps(Contract):
    """Explicit MetaX bindings; legacy wrapper names do not select the binary."""

    if _pap_rank is not None:
        pap_rank = staticmethod(_pap_rank.pap_rank)

    if _fpn is not None:
        pyramid_conv = staticmethod(_pyramid_conv)

    nms = staticmethod(continuous_nms)

    @cached_property
    def grouped_nms(self):
        # Older MACA extension builds can still use the original per-image path.
        kernel = getattr(load_binary().naive_nms, "grouped_mask", None)
        if kernel is None:
            return None
        self._grouped_mask = kernel
        return self._grouped_nms

    def _grouped_nms(self, boxes, ranks, threshold, limit):
        """UP supplies descending ranks with one nonzero class per valid box."""
        if ranks.shape[1] == 1:
            labels = (ranks[:, 0] > 0).int()
        else:
            scores, classes = ranks.max(dim=1)
            labels = torch.where(scores > 0, classes + 1, 0).int()
            # The predictor applies a global limit after merging all classes.
            limit = boxes.shape[1]
        keep = self._grouped_mask(
            boxes.contiguous(),
            labels.contiguous(),
            float(threshold),
            ALIGNED_FLAG.offset,
            limit,
        )
        batch, index = torch.nonzero(keep, as_tuple=True)
        return torch.stack((batch, labels[batch, index].long() - 1, index), 1)

    def roi_align(
        self,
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
        """ROI sampling and feature backward; preserve UP's alignment setting."""
        if aligned != ALIGNED_FLAG.aligned:
            raise ValueError("Alignment must match the selected UP configuration")
        from up.extensions.python.roi_align import RoIAlignFunction

        # Bypass the public .apply dispatcher to avoid routing into ourselves again.
        return Function.apply.__func__(
            RoIAlignFunction,
            features,
            rois,
            pooled_h,
            pooled_w,
            spatial_scale,
            sampling_ratio,
            pooled_mode,
        )

    def psroi_align(
        self, features, rois, group_size, spatial_scale, output_dim, sampling_ratio
    ):
        """Position-sensitive sampling, including channel mapping and backward."""
        from up.extensions.python.psroi_align import PSRoIAlignFunction

        return Function.apply.__func__(
            PSRoIAlignFunction,
            features,
            rois,
            group_size,
            spatial_scale,
            output_dim,
            sampling_ratio,
        )

    def psroi_pool(self, features, rois, group_size, spatial_scale, output_dim):
        """Position-sensitive pooling with the original bin rounding/backward."""
        from up.extensions.python.psroi_pool import PSRoIPoolFunction

        return Function.apply.__func__(
            PSRoIPoolFunction, features, rois, group_size, spatial_scale, output_dim
        )

    def deform_conv(
        self,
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
        """DCNv1; compute input, offset and weight gradients with the UP kernels."""
        from up.extensions.python.deformable_conv import DeformableConvFunction

        return Function.apply.__func__(
            DeformableConvFunction,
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
        )

    def naive_nms(self, dets, thresh, *, offset):
        """Sorted, offset-aware NMS; preserve the original mask/selection path."""
        if offset != ALIGNED_FLAG.offset:
            raise ValueError("Alignment must match the selected UP configuration")
        from up.extensions.python.nms import _nvidia_naive_nms

        return _nvidia_naive_nms(dets, thresh)

    def sigmoid_focal(
        self, preds, targets, weight_pos, gamma, alpha, num_classes, reduction
    ):
        """Sigmoid Focal with original label, normalizer and logits-gradient rules."""
        from up.extensions.python.focal_loss import SigmoidFocalLossFunction

        return Function.apply.__func__(
            SigmoidFocalLossFunction,
            preds,
            targets,
            weight_pos,
            gamma,
            alpha,
            num_classes,
            reduction,
        )

    def softmax_focal(self, preds, targets, weight_pos, gamma, alpha, num_classes):
        """Softmax Focal; preserve background weighting and logits backward."""
        from up.extensions.python.focal_loss import SoftmaxFocalLossFunction

        return Function.apply.__func__(
            SoftmaxFocalLossFunction,
            preds,
            targets,
            weight_pos,
            gamma,
            alpha,
            num_classes,
        )

    def cross_focal(
        self,
        preds,
        targets,
        weight_pos,
        gamma,
        alpha,
        num_classes,
        gt_class_to_avoid,
        reduction,
    ):
        """Cross Focal; keep packed neg_map and the original scalar output."""
        from up.extensions.python.cross_focal_loss import CrossSigmoidFocalLossFunction

        return Function.apply.__func__(
            CrossSigmoidFocalLossFunction,
            preds,
            targets,
            weight_pos,
            gamma,
            alpha,
            num_classes,
            gt_class_to_avoid,
            reduction,
        )

    def overlap(self, b1, b2, mode="IoU"):
        """YOLOX OTA box overlap; retain +1 coordinates and empty-output shape."""
        from up.extensions.python.iou_overlap import _nvidia_gpu_iou_overlap

        return _nvidia_gpu_iou_overlap(b1, b2, mode)

    box_overlap = overlap
    sigmoid_focal_loss = sigmoid_focal

    def bev_iou(self, boxes_a, boxes_b):
        """Rotated BEV IoU; the original geometry kernel has no backward."""
        from up.extensions.python.iou3d_nms_utils import _nvidia_boxes_iou_bev

        return _nvidia_boxes_iou_bev(boxes_a, boxes_b)

    def iou3d(self, boxes_a, boxes_b):
        """3D IoU; preserve the differentiable outer height/volume expressions."""
        from up.extensions.python.iou3d_nms_utils import _nvidia_boxes_iou3d_gpu

        return _nvidia_boxes_iou3d_gpu(boxes_a, boxes_b)

    def nms3d(self, boxes, scores, thresh, pre_maxsize=None, **kwargs):
        """Rotated 3D NMS; return original indices and None, with no backward."""
        from up.extensions.python.iou3d_nms_utils import _nvidia_nms_gpu

        return _nvidia_nms_gpu(boxes, scores, thresh, pre_maxsize, **kwargs)

    def nms3d_normal(self, boxes, scores, thresh, **kwargs):
        """Axis-aligned 3D NMS; do not substitute rotated overlap rules."""
        from up.extensions.python.iou3d_nms_utils import _nvidia_nms_normal_gpu

        return _nvidia_nms_normal_gpu(boxes, scores, thresh, **kwargs)

    def points_in_boxes(self, points, boxes):
        """Point-to-box assignment; return int32 indices, with -1 for no hit."""
        from up.extensions.python.roiaware_pool3d_utils import (
            _nvidia_points_in_boxes_gpu,
        )

        return _nvidia_points_in_boxes_gpu(points, boxes)

    def roiaware(
        self, rois, pts, pts_feature, out_size, max_pts_each_voxel, pool_method
    ):
        """Voxel max/avg pooling; retain saved indices and feature backward."""
        from up.extensions.python.roiaware_pool3d_utils import RoIAwarePool3dFunction

        return Function.apply.__func__(
            RoIAwarePool3dFunction,
            rois,
            pts,
            pts_feature,
            out_size,
            max_pts_each_voxel,
            pool_method,
        )

    def roipoint(
        self, points, point_features, boxes3d, pool_extra_width, num_sampled_points=512
    ):
        """Point sampling and empty flags; original backward remains unsupported."""
        from up.extensions.python.roipoint_pool3d_utils import RoIPointPool3dFunction

        return Function.apply.__func__(
            RoIPointPool3dFunction,
            points,
            point_features,
            boxes3d,
            pool_extra_width,
            num_sampled_points,
        )
