"""Dispatch to the selected UP platform in the isolated MMDetection copy."""

import importlib
import pickle
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from target import BACKEND, PLATFORM

if PLATFORM == "cambricon_mlu":
    import torch_mlu  # noqa: F401
elif PLATFORM == "ascend_npu":
    import torch_npu  # noqa: F401

pap = (
    None if PLATFORM == "nvidia" else importlib.import_module(f"pap_ops.{PLATFORM}.pap")
)
after_step = getattr(pap, "trim_cache", None)


def init_group(rank, **kwargs):
    if PLATFORM == "nvidia":
        kwargs["device_id"] = torch.device("cuda", rank)
    dist.init_process_group(BACKEND, **kwargs)


def loader_options(training, workers):
    if hasattr(pap, "loader_options"):
        return pap.loader_options(training, workers)
    return {}


def install(cfg, *, training=True, search=False):
    if hasattr(pap, "pap_linear"):
        loss = importlib.import_module("mmdet.models.losses.paploss")
        loss._linear = pap.pap_linear
    if PLATFORM == "ascend_npu":
        from pap_ops.ascend_npu import pap_faster

        pap_faster.install(cfg, training=training, search=search)


def gather(results, parts):
    if PLATFORM == "nvidia":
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
