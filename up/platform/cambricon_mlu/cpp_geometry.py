"""UP's native 3D geometry and point pooling adapters."""
import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from . import geometry_ops as reference
from .cpp_ops import _enabled, _extension


def bev_iou(boxes_a, boxes_b):
    if not _enabled("bev_iou"):
        return reference.bev_iou(boxes_a, boxes_b)
    return _extension().bev_iou(boxes_a, boxes_b)


class _Iou3d(Function):
    @staticmethod
    def forward(ctx, a, b):
        output, bev = _extension().iou3d(a, b, None, None, False, False)
        ctx.save_for_backward(a, b, bev)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return tuple(_extension().iou3d(*ctx.saved_tensors, grad, *ctx.needs_input_grad))


def iou3d(boxes_a, boxes_b):
    if not _enabled("iou3d"):
        return reference.iou3d(boxes_a, boxes_b)
    return _Iou3d.apply(boxes_a, boxes_b)


def nms3d(boxes, scores, thresh, pre_maxsize=None, **kwargs):
    if not _enabled("nms3d"):
        return reference.nms3d(boxes, scores, thresh, pre_maxsize, **kwargs)
    limit = boxes.shape[0] if pre_maxsize is None else pre_maxsize
    if limit < 0:
        limit = max(boxes.shape[0] + limit, 0)
    return _extension().nms3d(boxes, scores, thresh, limit, False), None


def nms3d_normal(boxes, scores, thresh, **kwargs):
    if not _enabled("nms3d_normal"):
        return reference.nms3d_normal(boxes, scores, thresh, **kwargs)
    return _extension().nms3d(boxes, scores, thresh, boxes.shape[0], True), None


def points_in_boxes(points, boxes):
    if not _enabled("points_in_boxes"):
        return reference.points_in_boxes(points, boxes)
    return _extension().points_in_boxes(points, boxes)


class _RoiAware(Function):
    @staticmethod
    def forward(ctx, rois, points, features, size, capacity, maximum):
        result, slots, argmax = _extension().roiaware(
            rois, points, features, size, capacity, maximum, None, None, None
        )
        ctx.save_for_backward(rois, points, features, slots, argmax)
        ctx.parameters = size, capacity, maximum
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        rois, points, features, slots, argmax = ctx.saved_tensors
        result, _, _ = _extension().roiaware(
            rois, points, features, *ctx.parameters, grad, slots, argmax
        )
        return None, None, result, None, None, None


def roiaware(rois, pts, pts_feature, out_size, max_pts_each_voxel, pool_method):
    if not _enabled("roiaware"):
        return reference.roiaware(rois, pts, pts_feature, out_size, max_pts_each_voxel, pool_method)
    if pool_method not in {"avg", "max"}:
        raise ValueError("RoIAware pooling method must be avg or max")
    shape = (out_size,) * 3 if isinstance(out_size, int) else tuple(out_size)
    return _RoiAware.apply(rois, pts, pts_feature, shape, max_pts_each_voxel, pool_method == "max")


def roipoint(points, point_features, boxes3d, pool_extra_width, num_sampled_points=512):
    if not _enabled("roipoint"):
        return reference.roipoint(points, point_features, boxes3d, pool_extra_width, num_sampled_points)
    if torch.is_grad_enabled() and any(x.requires_grad for x in (points, point_features, boxes3d)):
        raise NotImplementedError("UP RoIPointPool3d does not support backward")
    width = (pool_extra_width,) * 3 if isinstance(pool_extra_width, (int, float)) else tuple(pool_extra_width)
    return _extension().roipoint(points, point_features, boxes3d, width, num_sampled_points)

