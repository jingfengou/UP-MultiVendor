"""AscendC group-wise NMS for the FP32 Faster R-CNN proposal and PAP heads."""

import ctypes
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from up.utils.general.global_flag import ALIGNED_FLAG
from up.utils.general.log_helper import default_logger as logger

from .nms import naive_nms

# Keep the source in the Ascend Python package, including in wheel installations.
_SOURCE = r"""
#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent E>
__aicore__ inline void Sync() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

// Each AIV processes an independent (image, level) or (image, class) list.
// Coordinates and ranks are FP32; higher priority boxes come first.
// Width is padded to 256 so the bit masks occupy complete 32-byte blocks.
__global__ __aicore__ void grouped_suppression(
    GM_ADDR coords, GM_ADDR ranks, GM_ADDR keep, uint32_t classes,
    uint32_t width, uint32_t count, uint32_t limit, float threshold) {
    const uint32_t id = GetBlockIdx();
    GlobalTensor<float> boxes, scores, output;
    boxes.SetGlobalBuffer((__gm__ float*)coords + (id / classes) * 4 * width);
    scores.SetGlobalBuffer((__gm__ float*)ranks + id * width);
    output.SetGlobalBuffer((__gm__ float*)keep + id * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 9 * width * sizeof(float) + width / 4);
    auto x1 = storage.Get<float>();
    auto y1 = x1[width];
    auto x2 = x1[2 * width];
    auto y2 = x1[3 * width];
    auto flags = x1[4 * width];
    auto area = x1[5 * width];
    auto dx = x1[6 * width];
    auto dy = x1[7 * width];
    auto tmp = x1[8 * width];
    auto blocked = x1[9 * width].ReinterpretCast<uint16_t>();
    auto bits = blocked[width / 16];

    DataCopy(x1, boxes, 4 * width);
    DataCopy(flags, scores, width);
    Sync<HardEvent::MTE2_V>();
    Sync<HardEvent::MTE2_S>();
    Duplicate(blocked, (uint16_t)0, width / 16);
    Sub(dx, x2, x1, width);
    Sub(dy, y2, y1, width);
    Mul(area, dx, dy, width);
    Sync<HardEvent::V_S>();

    uint32_t selected = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (selected == limit || flags.GetValue(i) <= 0.0f ||
            (blocked.GetValue(i / 16) & (1U << (i % 16)))) {
            flags.SetValue(i, 0.0f);
            continue;
        }
        flags.SetValue(i, 1.0f);
        ++selected;
        if (selected == limit || i + 1 == count) continue;
        const float left = x1.GetValue(i), right = x2.GetValue(i);
        const float top = y1.GetValue(i), bottom = y2.GetValue(i);
        const float size = area.GetValue(i);
        // Earlier boxes can no longer influence the output.
        const uint32_t start = (i / 256) * 256;
        const uint32_t n = width - start;
        Mins(dx, x2[start], right, n);
        Maxs(tmp, x1[start], left, n);
        Sub(dx, dx, tmp, n);
        Maxs(dx, dx, 0.0f, n);
        Mins(dy, y2[start], bottom, n);
        Maxs(tmp, y1[start], top, n);
        Sub(dy, dy, tmp, n);
        Maxs(dy, dy, 0.0f, n);
        Mul(dx, dx, dy, n);
        Adds(tmp, area[start], size, n);
        Sub(tmp, tmp, dx, n);
        Div(dy, dx, tmp, n);
        CompareScalar(bits.ReinterpretCast<uint8_t>(), dy, threshold, CMPMODE::GT, n);
        auto mask = blocked[start / 16];
        Or(mask, mask, bits, n / 16);
        Sync<HardEvent::V_S>();
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(output, flags, width);
}

extern "C" void suppress(void* stream, unsigned char* boxes, unsigned char* ranks,
                        unsigned char* output, uint32_t groups, uint32_t classes,
                        uint32_t width, uint32_t count, uint32_t limit, float threshold) {
    grouped_suppression<<<groups * classes, nullptr, stream>>>(
        boxes, ranks, output, classes, width, count, limit, threshold);
}
"""


@lru_cache(maxsize=1)
def build_suppression():
    """Compile only when the 910B2C PAP path is selected, before the first batch."""
    compiler = shutil.which("bisheng")
    if compiler is None:
        return None
    try:
        with TemporaryDirectory(prefix="up-ascend-") as directory:
            src = Path(directory) / "grouped_nms.asc"
            src.write_text(_SOURCE, encoding="utf8")
            library = src.with_suffix(".so")
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    "--npu-arch=dav-2201",
                    str(src),
                    "-o",
                    str(library),
                ],
                check=True,
                cwd=directory,
                capture_output=True,
                timeout=120,
            )
            launch = ctypes.CDLL(str(library)).suppress
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("AscendC NMS unavailable, using per-class NMS: %s", error)
        return None
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 5 + [ctypes.c_float]
    launch.restype = None
    return launch


def _large_groups(boxes, ranks, threshold, limit):
    # Custom recipes can exceed the per-core UB capacity.
    kept = []
    for b, scores in enumerate(ranks):
        for c, score in enumerate(scores):
            ids = torch.nonzero(score > 0).flatten()
            if ids.numel():
                rows = torch.cat((boxes[b, ids], score[ids, None]), 1)
                selected = ids[
                    naive_nms(rows, threshold, offset=ALIGNED_FLAG.offset)[:limit]
                ]
                kept.append(
                    torch.stack(
                        (
                            torch.full_like(selected, b),
                            torch.full_like(selected, c),
                            selected,
                        ),
                        1,
                    )
                )
    return torch.cat(kept) if kept else boxes.new_empty((0, 3), dtype=torch.long)


@torch.no_grad()
def grouped_nms(boxes, ranks, threshold, limit):
    """UP supplies boxes in priority order and zero ranks for masked entries."""
    groups, classes, count = ranks.shape
    if (
        boxes.shape != (groups, count, 4)
        or boxes.device != ranks.device
        or boxes.device.type != "npu"
        or boxes.dtype != torch.float32
        or ranks.dtype != torch.float32
    ):
        raise ValueError(
            "Expected matching NPU float32 boxes [B,K,4] and ranks [B,C,K]"
        )
    if not groups or not count or not classes or limit <= 0:
        return boxes.new_empty((0, 3), dtype=torch.long)
    launch = build_suppression()
    if count > 4096 or launch is None:
        return _large_groups(boxes, ranks, threshold, limit)
    width = (count + 255) // 256 * 256
    coords = F.pad(boxes.transpose(1, 2).contiguous(), (0, width - count))
    if ALIGNED_FLAG.offset:
        coords[:, 2:] += ALIGNED_FLAG.offset
    scores = F.pad(ranks.contiguous(), (0, width - count))
    keep = torch.empty_like(scores)
    with torch.npu.device(boxes.device):
        stream = torch.npu.current_stream()
        # Native launches must follow all pending PyTorch queue submissions.
        stream.synchronize()
        launch(
            stream,
            coords.data_ptr(),
            scores.data_ptr(),
            keep.data_ptr(),
            groups,
            classes,
            width,
            count,
            min(count, limit),
            threshold,
        )
        return torch.nonzero(keep[..., :count])
