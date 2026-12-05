"""Dispatch verified MLU590 kernels, with Torch as the portable fallback."""

from functools import lru_cache
from importlib import import_module
from os import getenv

import torch

from up.platform import torch_native

_MODES = {"IoU": 0, "IoF": 1, "IoS": 2}
_VERIFIED = frozenset(
    {
        "overlap",
        "naive_nms",
    }
)


def _enabled(operation):
    selection = getenv("UP_MLU_CPP_OPS", "1")
    return (
        operation in _VERIFIED
        and (selection == "1" or operation in selection.split(","))
        and _installed_extension() is not None
    )


def _mlu_fp32(first, *rest):
    return (
        first.device.type == "mlu"
        and first.dtype == torch.float32
        and all(
            item.device == first.device and item.dtype == first.dtype for item in rest
        )
    )


@lru_cache(maxsize=1)
def _installed_extension():
    try:
        return import_module("._mlu_native", __package__)
    except (ImportError, OSError):
        return None


def _extension():
    module = _installed_extension()
    if module is None:
        raise RuntimeError(
            "Build the Cambricon extension with "
            "UP_BUILD_PLATFORM=cambricon_mlu python setup.py build_ext --inplace"
        )
    return module


def overlap(b1, b2, mode="IoU"):
    """Use BANG C for FP32 pairwise box overlap."""
    if not _enabled("overlap") or not _mlu_fp32(b1, b2):
        return torch_native.overlap(b1, b2, mode)
    if mode not in _MODES:
        raise ValueError("overlap mode must be IoU, IoF or IoS")
    return _extension().overlap(b1, b2, _MODES[mode])


def naive_nms(dets, thresh, *, offset):
    """Suppress presorted boxes using the requested coordinate offset."""
    if (
        not _enabled("naive_nms")
        or dets.device.type != "mlu"
        or len(dets) > 32768
        or dets.dtype != torch.float32
    ):
        return torch_native.naive_nms(dets, thresh, offset=offset)
    return _extension().naive_nms(dets, thresh, offset)
