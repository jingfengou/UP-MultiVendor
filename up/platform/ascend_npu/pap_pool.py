"""Collect PAP training RoIs in level order directly into the 7x7 box-head buffer."""

from functools import partial

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from up.extensions import RoIAlignPool
from up.tasks.det.models.utils.assigner import get_rois_target_levels, map_rois_to_level
from up.tasks.det.plugins.faster_rcnn.heads import BboxFC, BboxFCPre
from up.utils.general.global_flag import ALIGNED_FLAG

from .pap_projection import Projection
from .pap_roi import _run, build_roi, roi_align
from .subsample import _plain_grid


class _Levels(torch.autograd.Function):
    """Write large RoI groups directly into the input to the box head."""

    @staticmethod
    def forward(ctx, table, sizes, *tensors):
        ctx.save_for_backward(table)
        ctx.sizes = sizes
        output = table.new_empty((len(table), 256, 7, 7))
        start = 0
        spec = []
        for i, (n, x) in enumerate(zip(sizes, tensors)):
            end = start + n
            if n >= 128:
                pixels = x.permute(0, 2, 3, 1)
                scale = 1.0 / (4 << i)
                _run(pixels, table[start:end], output[start:end], scale, 0)
                spec.append((pixels.shape, scale))
            else:
                if n:
                    output[start:end].copy_(x)
                spec.append(None)
            start = end
        ctx.spec = spec
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (table,) = ctx.saved_tensors
        values = []
        start = 0
        for n, spec in zip(ctx.sizes, ctx.spec):
            end = start + n
            if not n:
                values.append(None)
            elif spec is None:
                values.append(grad[start:end])
            else:
                shape, scale = spec
                dx = grad.new_zeros(shape)
                _run(dx, table[start:end], grad[start:end].contiguous(), scale, 1)
                values.append(dx.permute(0, 3, 1, 2))
            start = end
        return None, None, *values


def _group(rois, features, fc=None):
    batch = features[0].size(0)
    ids, left, top, right, bottom = rois.unbind(1)
    valid = (
        (ids >= 0)
        & (ids < batch)
        & (ids == ids.floor())
        & (left >= 0)
        & (top >= 0)
        & (right > left)
        & (bottom > top)
        & (right <= 512)
        & (bottom <= 512)
    )
    levels = get_rois_target_levels([0, 1, 2, 3], 56, rois).int()
    # The stable secondary key retains the original order within each level.
    pos = torch.arange(len(rois), dtype=torch.int32, device=rois.device)
    _, order = (levels * len(rois) + pos).float().sort()
    sizes = torch.cat(
        [(levels == i).sum().view(1) for i in range(4)] + [valid.all().long().view(1)]
    ).tolist()
    if not sizes.pop():
        return None
    inverse = torch.empty_like(order)
    inverse[order] = pos.long()
    boxes = rois.index_select(0, order)
    table = F.pad(boxes.detach(), (0, 3))
    parts = []
    for i, (n, part) in enumerate(zip(sizes, boxes.split(sizes))):
        if n >= 128:
            parts.append(features[i])
        elif n:
            parts.append(
                roi_align(
                    features[i], part, 7, 7, 1.0 / (4 << i), 0, "AVG", aligned=True
                )
            )
        else:
            parts.append(None)
    if fc is not None and len(table) >= 8192:
        result, projected = Projection.apply(table, sizes, fc.weight, fc.bias, *parts)
    else:
        result = _Levels.apply(table, sizes, *parts)
        projected = None
    return result, boxes, inverse, projected


def _eligible(module, data):
    if (
        not module.training
        or not torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or torch.is_autocast_enabled("npu")
        or not ALIGNED_FLAG.aligned
        or module.roipool._forward_hooks
        or module.roipool._forward_pre_hooks
        or module.roipool._backward_hooks
        or module.roipool._backward_pre_hooks
        or not torch.is_tensor(data["strides"])
        or data["strides"].device.type != "cpu"
        or tuple(data["strides"].tolist()[:4]) != (4, 8, 16, 32)
    ):
        return False

    # Views of the packed FPN can retain their NCDHW tag. Require exact
    # unpadded storage as well as channels-last strides before direct access.
    features = data["features"]
    return len(features) >= 4 and all(
        x.device.type == "npu"
        and x.device == features[0].device
        and x.dtype == torch.float32
        and x.shape == (16, 256, 128 >> i, 128 >> i)
        and x.is_contiguous(memory_format=torch.channels_last)
        and _plain_grid(x)
        for i, x in enumerate(features[:4])
    )


def _forward(module, input, head=None):
    if not _eligible(module, input):
        return BboxFCPre.forward(module, input)

    record, rois, labels, boxes, weight = module.supervisor.get_targets(input)
    features = input["features"]
    projected = None
    packed = None
    if (
        rois.device == features[0].device
        and rois.dtype == torch.float32
        and rois.ndim == 2
        and rois.size(1) == 5
        and 128 <= len(rois) <= 65535
    ):
        packed = _group(rois, features, head.fc6 if head is not None else None)
    if packed is None:
        # Reuse the targets already sampled above, including degenerate boxes.
        parts, inverse = map_rois_to_level(module.levels, module.base_scale, rois)
        outputs = [
            module.roipool(rows, features[i], 4 << i)
            for i, rows in enumerate(parts)
            if len(rows)
        ]
        pooled = (
            torch.cat(outputs, 0) if outputs else features[0].new_empty((0, 256, 7, 7))
        )
        ordered = torch.cat(parts, 0)
    else:
        pooled, ordered, inverse, projected = packed
    result = dict(
        sample_record=record,
        cls_target=labels,
        loc_target=boxes,
        loc_weight=weight,
        pooled_feats=pooled,
        rois=ordered,
        recover_inds=inverse,
    )
    if head is not None:
        if projected is None:
            result.update(head(result))
        else:
            # A multi-output autograd Function cannot be modified in-place.
            hidden = head.relu(head.fc7(F.relu(projected)))
            predictions = (
                head.fc_rcnn_cls(hidden).float(),
                head.fc_rcnn_loc(hidden).float(),
            )
            result.update(bbox_preds=predictions, deploy_output_node=predictions)
    return result


def project_pair(pre, head, data):
    if (
        type(pre) is not BboxFCPre
        or getattr(pre.forward, "func", None) is not _forward
        or type(head) is not BboxFC
        or getattr(head.forward, "__func__", None) is not BboxFC.forward
        or type(head.fc6) is not torch.nn.Linear
        or getattr(head.fc6.forward, "__func__", None) is not torch.nn.Linear.forward
        or type(head.relu) is not torch.nn.ReLU
        or getattr(head.relu.forward, "__func__", None) is not torch.nn.ReLU.forward
        or any(
            not m.training
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            for m in (pre, head, head.fc6, head.relu)
        )
        or not _eligible(pre, data)
        or head.fc6.weight.shape != (1024, 12544)
        or head.fc6.bias is None
        or head.fc6.bias.shape != (1024,)
        or torch.npu.matmul.allow_hf32
        or any(
            t.device != data["features"][0].device
            or t.dtype != torch.float32
            or not t.is_contiguous()
            for t in (head.fc6.weight, head.fc6.bias)
        )
        or torch.npu.get_device_name(head.fc6.weight.device) != "Ascend910B2C"
    ):
        return False
    data.update(_forward(pre, data, head))
    return True


def optimize_pool(model):
    module = getattr(model, "bbox_head_pre_process", None)
    if (
        type(module) is BboxFCPre
        and getattr(module.forward, "__func__", None) is BboxFCPre.forward
        and module.levels == (0, 1, 2, 3)
        and module.base_scale == 56
        and type(module.roipool) is RoIAlignPool
        and getattr(module.roipool.forward, "__func__", None) is RoIAlignPool.forward
        and (
            module.roipool.pooled_h,
            module.roipool.pooled_w,
            module.roipool.sampling_ratio,
            module.roipool.pooled_mode,
        )
        == (7, 7, 0, "AVG")
        and build_roi() is not None
    ):
        module.forward = partial(_forward, module)
