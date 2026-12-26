"""MLU590 operations for the YOLO26s detection recipe."""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.yolo26.models.blocks import C3k2, Conv, DWConv
from up.tasks.det.plugins.yolo26.models.loss import TaskAlignedAssigner, complete_iou
from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP

from . import _yolo


class _Assign(TaskAlignedAssigner):
    def _sparse_metrics(
        self, scores, boxes, anchors, class_ids, targets, valid, expanded, kernels=None
    ):
        # Specialize only the 80x80, 40x40 and 20x20 grids. The parent still
        # handles top-k, conflicts, tie breaking and score normalization.
        if (
            scores.device.type != "mlu"
            or anchors.shape != (8400, 2)
            or expanded.dtype != torch.float32
            or valid.shape != (*targets.shape[:2], 1)
            or not 0 < valid.numel() < 250000
        ):
            return super()._sparse_metrics(
                scores, boxes, anchors, class_ids, targets, valid, expanded, kernels
            )
        inside = _yolo.candidates(
            anchors.T.float().contiguous(),
            expanded.contiguous(),
            valid.float().contiguous(),
            self.eps,
        )
        image, target, anchor = inside.nonzero(as_tuple=True)
        confidence = scores[image, anchor, class_ids[image, target]]
        iou = complete_iou(targets[image, target], boxes[image, anchor])
        iou = iou.squeeze(-1).clamp_(0).to(boxes.dtype)
        overlaps = boxes.new_zeros(inside.shape)
        overlaps[image, target, anchor] = iou
        metric = confidence.pow(0.5) * iou.pow(6.0)
        alignment = metric.new_zeros(inside.shape)
        alignment[image, target, anchor] = metric
        return inside, overlaps, alignment


class _NearestFP16(torch.autograd.Function):
    """Copy FP16 pixels exactly, but accumulate the four gradients in FP32."""

    @staticmethod
    def forward(ctx, x):
        ctx.shape = x.shape
        with torch.autocast("mlu", enabled=False):
            return F.interpolate(x, scale_factor=2, mode="nearest")

    @staticmethod
    def backward(ctx, grad):
        with torch.autocast("mlu", enabled=False):
            return torch.ops.aten.upsample_nearest2d_backward.default(
                grad.float(), grad.shape[-2:], ctx.shape, 2.0, 2.0
            ).half()


class _Upsample(nn.Upsample):
    def forward(self, x):
        if (
            self.training
            and x.device.type == "mlu"
            and x.dtype == torch.float16
            and torch.is_autocast_enabled("mlu")
            and torch.get_autocast_dtype("mlu") == torch.float16
        ):
            return _NearestFP16.apply(x)
        return super().forward(x)


class _Join(torch.autograd.Function):
    @staticmethod
    def forward(ctx, original, left, right, result):
        ctx.channels = left.size(1)
        return torch.cat((original, result), dim=1)

    @staticmethod
    def backward(ctx, grad):
        # Keep both original gradient edges and their accumulation order.
        return (None, *grad.split(ctx.channels, dim=1))


class _SingleBlock(C3k2):
    def __init__(self, module):
        nn.Module.__init__(self)
        self.c = module.c
        self.cv1, self.cv2, self.m = module.cv1, module.cv2, module.m
        self.training = module.training

    def forward(self, x):
        if not self.training or x.device.type != "mlu":
            return super().forward(x)
        feature = self.cv1(x)
        left, right = feature.chunk(2, dim=1)
        result = self.m[0](right)
        return self.cv2(_Join.apply(feature.detach(), left, right, result))


class _BatchNormSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps, momentum):
        with torch.autocast("mlu", enabled=False):
            avg, inv = torch.batch_norm_stats(x, eps)
            count = x.new_full((1,), x.numel() // x.size(1), dtype=torch.float32)
            torch.batch_norm_gather_stats_with_counts(
                x, avg[None], inv[None], mean, var, momentum, eps, count
            )
            z, y = _yolo.bn_silu(x, avg, inv, weight, bias)
            ctx.save_for_backward(x, weight, avg, inv, z)
            ctx.eps = eps
            return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, avg, inv, z = ctx.saved_tensors
        dz = torch.ops.aten.silu_backward.default(dy, z)
        dx, dw, db = torch.ops.aten.native_batch_norm_backward.default(
            dz, x, weight, None, None, avg, inv, True, ctx.eps, [True] * 3
        )
        return dx, dw, db, None, None, None, None


class _Conv(Conv):
    def __init__(self, module):
        nn.Module.__init__(self)
        self.conv, self.bn, self.act = module.conv, module.bn, module.act
        self.training = module.training

    def forward(self, x):
        x = self.conv(x)
        bn = self.bn
        if (
            self.training
            and bn.training
            and x.device.type == "mlu"
            and x.dtype == torch.float16
            and tuple(x.shape)
            in {(32, 32, 320, 320), (32, 64, 160, 160), (32, 128, 80, 80)}
            and x.is_contiguous(memory_format=torch.channels_last)
            and bn.track_running_stats
            and bn.affine
            and bn.momentum is not None
            and not bn._forward_hooks
            and not bn._forward_pre_hooks
            and all(
                t.dtype == torch.float32 and t.is_contiguous()
                for t in (bn.weight, bn.bias, bn.running_mean, bn.running_var)
            )
        ):
            bn.num_batches_tracked.add_(1)
            return _BatchNormSiLU.apply(
                x,
                bn.weight,
                bn.bias,
                bn.running_mean,
                bn.running_var,
                bn.eps,
                bn.momentum,
            )
        return self.act(bn(x))


def optimize_yolo_training(model):
    enabled = False
    for module in model.modules():
        if not isinstance(module, YOLO26ForUP) or module.task != "detect":
            continue
        enabled = True
        net = module.network
        module.prepare_criterion()
        for loss in (net.criterion.one2one, net.criterion.one2many):
            a = loss.assigner
            if type(a) is TaskAlignedAssigner:
                loss.assigner = _Assign(
                    a.classes,
                    a.strides,
                    a.stride_ratio,
                    a.topk,
                    a.final_topk,
                    sparse=True,
                )
        # Walk bottom-up to keep the original parameter identities and names.
        for parent in reversed(list(net.modules())):
            for key, layer in parent.named_children():
                if layer._forward_hooks or layer._forward_pre_hooks:
                    continue
                if (
                    type(layer) in (Conv, DWConv)
                    and type(layer.bn) is nn.BatchNorm2d
                    and type(layer.act) is nn.SiLU
                ):
                    setattr(parent, key, _Conv(layer))
                elif type(layer) is C3k2 and len(layer.m) == 1:
                    setattr(parent, key, _SingleBlock(layer))
                elif (
                    type(layer) is nn.Upsample
                    and layer.scale_factor == 2
                    and layer.mode == "nearest"
                ):
                    setattr(
                        parent,
                        key,
                        _Upsample(scale_factor=2, mode="nearest").train(layer.training),
                    )
    return enabled


def try_ema(targets, sources, decay):
    if not targets or any(
        t.device.type != "mlu" or t.dtype != torch.float32 for t in (*targets, *sources)
    ):
        return False
    torch._foreach_mul_(targets, decay)
    torch._foreach_add_(targets, torch._foreach_mul(sources, 1 - decay))
    return True


def _orthogonalize_batch(inputs):
    x = torch.stack(inputs).bfloat16()
    x /= torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + 1e-7
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.transpose(-2, -1)
    for _ in range(5):
        gram = x.bmm(x.transpose(-2, -1))
        polynomial = -4.7750 * gram + (2.0315 * gram).bmm(gram)
        x = 3.4445 * x + polynomial.bmm(x)
    return x.transpose(-2, -1) if transpose else x


class GroupedMuon:
    """Batch independent matrices, preserving per-parameter momentum and LR."""

    def __init__(self, orthogonalize):
        self.orthogonalize = orthogonalize

    def __call__(self, matrices):
        buckets = defaultdict(list)
        outputs = [None] * len(matrices)
        for i, matrix in enumerate(matrices):
            buckets[matrix.device, matrix.dtype, matrix.shape].append(i)
        for (device, _, _), indices in buckets.items():
            chunk_size = max(1, min(32, 4194304 // matrices[indices[0]].numel()))
            for start in range(0, len(indices), chunk_size):
                chunk = indices[start : start + chunk_size]
                if device.type != "mlu" or len(chunk) == 1:
                    for i in chunk:
                        outputs[i] = self.orthogonalize(matrices[i])
                else:
                    batch = _orthogonalize_batch([matrices[i] for i in chunk])
                    for i, value in zip(chunk, batch.unbind(), strict=True):
                        outputs[i] = value
        return outputs

    @staticmethod
    def step_group(optimizer, group, transformed):
        params = group["params"]
        key = "momentum_buffer_SGD" if group["use_muon"] else "momentum_buffer"
        if not params or any(
            p.grad is None
            or p.device.type != "mlu"
            or p.dtype != torch.float32
            or key not in optimizer.state[p]
            for p in params
        ):
            return False
        batches = defaultdict(list)
        for i, p in enumerate(params):
            lr = optimizer._lr(group, i)
            if group["use_muon"]:
                grad = p.grad
                update = transformed[i].mul_(
                    max(1, grad.size(-2) / grad.size(-1)) ** 0.5
                )
                p.add_(update.reshape_as(p), alpha=-(lr * optimizer.muon))
                lr *= optimizer.sgd
            batches[lr].append((p, p.grad, optimizer.state[p][key]))
        momentum = group["momentum"]
        for lr, batch in batches.items():
            weights, grads, buffers = map(list, zip(*batch, strict=True))
            if group["weight_decay"]:
                grads = torch._foreach_add(grads, weights, alpha=group["weight_decay"])
            torch._foreach_mul_(buffers, momentum)
            torch._foreach_add_(buffers, grads)
            updates = (
                torch._foreach_add(grads, buffers, alpha=momentum)
                if group["nesterov"]
                else buffers
            )
            torch._foreach_add_(weights, updates, alpha=-lr)
        return True
