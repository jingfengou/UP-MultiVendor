import os
import pickle
import tempfile
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision
from target import BACKEND
from target import SIDE as side

if side == "MLU590":
    import torch_mlu  # noqa: F401
elif side == "910B":
    import torch_npu  # noqa: F401


def init_group(rank, **kwargs):
    if side == "A100":
        kwargs["device_id"] = torch.device("cuda", rank)
    dist.init_process_group(BACKEND, **kwargs)


def loader_options(training):
    if side != "MLU590":
        return {}
    return dict(multiprocessing_context="spawn", persistent_workers=training)


def cpu_nms(dets, threshold):
    rows = dets.contiguous().cpu()
    return torchvision.ops.nms(rows[:, :4], rows[:, 4], threshold).to(dets.device)


def grouped_rpn_nms(boxes, scores, levels, nms_cfg):
    """NMS for clipped RPN boxes ordered by ascending FPN level."""
    if len(boxes) == 0:
        return torch.cat((boxes, scores[:, None]), dim=1), levels
    level_values = levels.to(boxes)
    offsets = level_values * (boxes.max() + 1)
    # Keep upstream's shifted coordinates and rounding, with one host copy.
    rows = torch.cat(
        (boxes + offsets[:, None], scores[:, None], level_values[:, None]), dim=1
    ).cpu()
    _, counts = rows[:, 5].unique_consecutive(return_counts=True)
    kept = []
    start = 0
    for group in rows.split(counts.tolist()):
        indices = torchvision.ops.nms(group[:, :4], group[:, 4], nms_cfg["iou_thr"])
        kept.append(indices + start)
        start += len(group)

    # Groups are traversed in input order and CPU NMS is stable within a group.
    indices = torch.cat(kept)
    order = rows[indices, 4].argsort(descending=True, stable=True)
    keep = indices[order].to(boxes.device)
    return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep


def block_rpn_nms(boxes, scores, levels, nms_cfg, *, limit):
    from block_nms import block_nms

    if not len(boxes):
        return torch.cat((boxes, scores[:, None]), dim=1), levels
    offsets = levels.to(boxes) * (boxes.max() + 1)
    keep = block_nms(boxes + offsets[:, None], scores, nms_cfg["iou_thr"], limit=limit)
    return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep


def install(cfg=None, *, training=True):
    if side != "910B":
        return
    from mmdet.models.dense_heads import paploss_rpn_head
    from mmdet.ops import batched_nms
    from mmdet.ops.nms import nms_ext
    from mmdet.ops.roi_align import RoIAlign
    from torch_npu.contrib.module.roi_align import roi_align

    def roi(layer, features, boxes):
        return roi_align(
            features.contiguous(),
            boxes.contiguous(),
            layer.out_size,
            layer.spatial_scale,
            layer.sample_num,
            layer.aligned,
        )

    nms_ext.nms = cpu_nms
    mode = os.getenv("PAP_910B_NMS", "cpu")
    if mode == "hybrid":
        mode = "block" if training else "grouped"
    paploss_rpn_head.batched_nms = batched_nms
    if mode == "grouped":
        paploss_rpn_head.batched_nms = grouped_rpn_nms
    elif mode == "block":
        # Only the RPN consumes a fixed prefix. Never truncate a generic NMS call.
        proposal = cfg.train_cfg.rpn_proposal if training else cfg.test_cfg.rpn
        if proposal.nms_post <= 0:
            raise ValueError("PAP block NMS requires positive RPN proposal limits")
        paploss_rpn_head.batched_nms = partial(block_rpn_nms, limit=proposal.nms_post)
    elif mode != "cpu":
        raise ValueError(f"Unknown PAP_910B_NMS mode: {mode}")
    RoIAlign.forward = roi


def gather(results, parts):
    if side == "A100":
        return dist.gather_object(results, parts, dst=0)
    # One local node. Avoid gather_object, which is not supported on all backends.
    folders = [tempfile.mkdtemp(prefix="pap-eval-") if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(folders, src=0)
    path = Path(folders[0])
    (path / str(dist.get_rank())).write_bytes(pickle.dumps(results))
    dist.barrier()
    if parts is not None:
        for i in range(len(parts)):
            file = path / str(i)
            parts[i] = pickle.loads(file.read_bytes())
            file.unlink()
        path.rmdir()
