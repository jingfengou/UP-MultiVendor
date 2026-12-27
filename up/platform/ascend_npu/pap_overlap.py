"""Overlap PAP ground truth assignment with its C8 feature pyramid on Ascend."""

from functools import lru_cache, partial

import torch

from up.tasks.det.models.postprocess.roi_supervisor import RpnSupervisor
from up.tasks.det.plugins.pap.postprocess import PAPRPNPost


@lru_cache(maxsize=8)
def _auxiliary(device):
    return torch.npu.Stream(device=device)


def _record_tensors(values, stream):
    for value in values:
        if isinstance(value, (tuple, list)):
            _record_tensors(value, stream)
        elif torch.is_tensor(value) and value.device.type == "npu":
            value.record_stream(stream)


def _prepare(post, inputs, predictions, shapes):
    overlap = inputs.get("_pap_stream") is not None
    result = PAPRPNPost._prepare(post, inputs, predictions, shapes)
    if overlap:
        # The base implementation waits for assignment before the loss.
        # Keep its side-stream allocations alive through all consumers too.
        main = torch.npu.current_stream(predictions[0][0].device)
        _record_tensors(result, main)
        _record_tensors(inputs["_pap_targets"].values(), main)
    return result


def assignment_stream(post, inputs, device):
    if (
        type(post) is not PAPRPNPost
        or not post.training
        or type(post.supervisor) is not RpnSupervisor
        or getattr(post.forward, "__func__", None) is not PAPRPNPost.forward
        or getattr(post._prepare, "func", None) is not _prepare
        or post._forward_pre_hooks
        or "gt_bboxes" not in inputs
        or torch.are_deterministic_algorithms_enabled()
        or "_pap_stream" in inputs
    ):
        return None
    # No predictions are read by RpnSupervisor. Order GT and ignore-region
    # copies before matching, but leave the independent feature path free.
    stream = _auxiliary(device)
    stream.wait_stream(torch.npu.current_stream(device))
    _record_tensors((inputs["gt_bboxes"], inputs.get("gt_ignores")), stream)
    return stream


def optimize_assignment(post):
    if (
        type(post) is PAPRPNPost
        and getattr(post._prepare, "__func__", None) is PAPRPNPost._prepare
        and getattr(post._targets, "__func__", None) is PAPRPNPost._targets
    ):
        post._prepare = partial(_prepare, post)
