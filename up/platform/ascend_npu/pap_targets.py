"""Batched FP32 target assignment for aligned PAP training on Ascend 910B2C."""

import ctypes
from functools import lru_cache

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from up.runtime import get_runtime
from up.tasks.det.models.utils.bbox_helper import bbox2offset, normalize_offset
from up.utils.general.global_flag import ALIGNED_FLAG

from .compiler import active_stream, compile_kernel
from .overlap import overlap

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t tile = 2048;
template <HardEvent E>
__aicore__ inline void barrier() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
}

// Coordinates are planar, GT records have eight FP32 words including a validity flag.
// One block processes the same candidates against all GT boxes of one image.
__global__ __aicore__ void pap_iou(
    GM_ADDR coords, GM_ADDR groundTruth, GM_ADDR output,
    uint32_t perImage, uint32_t width, uint32_t count, uint32_t continuous) {
    uint32_t id = GetBlockIdx();
    uint32_t batch = id / (width / tile);
    uint32_t start = (id % (width / tile)) * tile;
    GlobalTensor<float> boxes, gt, result;
    boxes.SetGlobalBuffer((__gm__ float*)coords + batch * perImage * 4 * width + start);
    gt.SetGlobalBuffer((__gm__ float*)groundTruth + batch * count * 8);
    result.SetGlobalBuffer((__gm__ float*)output + batch * count * width + start);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (8 * tile + count * 8) * sizeof(float));
    auto x1 = storage.Get<float>();
    auto y1 = x1[tile];
    auto x2 = x1[2 * tile];
    auto y2 = x1[3 * tile];
    auto area = x1[4 * tile];
    auto w = x1[5 * tile];
    auto h = x1[6 * tile];
    auto tmp = x1[7 * tile];
    auto g = x1[8 * tile];
    DataCopy(g, gt, count * 8);
    DataCopy(x1,boxes,tile);
    DataCopy(y1,boxes[width],tile);
    DataCopy(x2,boxes[2 * width],tile);
    DataCopy(y2,boxes[3 * width],tile);
    barrier<HardEvent::MTE2_V>();
    barrier<HardEvent::MTE2_S>();
    // Legacy callers use inclusive pixels. Continuous RoIs exclude both +1 terms.
    const float offset = continuous ? 0.0f : 1.0f;
    Sub(w,x2,x1,tile);
    if (!continuous) Adds(w,w,1.0f,tile);
    Sub(h,y2,y1,tile);
    if (!continuous) Adds(h,h,1.0f,tile);
    Mul(area,w,h,tile);
    for (uint32_t i = 0; i < count; ++i) {
        if (i) barrier<HardEvent::MTE3_V>();
        if (g.GetValue(i*8+4) == 0.0f) {
            Duplicate(h,continuous ? -1.0f : 0.0f,tile);
        } else {
            const float left=g.GetValue(i*8), top=g.GetValue(i*8+1);
            const float right=g.GetValue(i*8+2), bottom=g.GetValue(i*8+3);
            const float size=(right-left+offset)*(bottom-top+offset);
            Mins(w,x2,right,tile);
            Maxs(tmp,x1,left,tile);
            Sub(w,w,tmp,tile);
            if (!continuous) Adds(w,w,1.0f,tile);
            Maxs(w,w,0.0f,tile);
            Mins(h,y2,bottom,tile);
            Maxs(tmp,y1,top,tile);
            Sub(h,h,tmp,tile);
            if (!continuous) Adds(h,h,1.0f,tile);
            Maxs(h,h,0.0f,tile);
            Mul(w,w,h,tile);
            Adds(tmp,area,size,tile);
            Sub(tmp,tmp,w,tile);
            Maxs(tmp,tmp,continuous ? 1e-6f : 1.0f,tile);
            Div(h,w,tmp,tile);
        }
        barrier<HardEvent::V_MTE3>();
        DataCopy(result[i*width],h,tile);
    }
}
extern "C" void batch_iou(void* stream, unsigned char* coords, unsigned char* gt,
                           unsigned char* out, uint32_t perImage, uint32_t batch,
                           uint32_t width, uint32_t count, uint32_t continuous) {
    pap_iou<<<batch*(width/tile), nullptr, stream>>>(coords,gt,out,perImage,width,count,continuous);
}
"""


@lru_cache(maxsize=1)
def build_iou():
    return compile_kernel(
        _SOURCE, "batch_iou", [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 5
    )


def _ground_truth(images):
    gt = pad_sequence(images, batch_first=True)
    if not gt.size(1):
        gt = gt.new_zeros((len(images), 1, 5))
    valid = (gt[..., 2:4] - gt[..., :2] + ALIGNED_FLAG.offset > 1).all(-1)
    # Preserve filter_by_size ordering, including holes inside an image.
    width = gt.size(1)
    order = (torch.arange(width, device=gt.device) + (~valid).long() * width).argsort(1)
    return gt.gather(1, order[..., None].expand_as(gt)), valid.gather(1, order)


def _supported(boxes, inputs):
    images = inputs["gt_bboxes"]
    if not images or not len(boxes) or ALIGNED_FLAG.offset != 0:
        return False
    return (
        boxes.device.type == "npu"
        and boxes.dtype == torch.float32
        and all(
            g.device == boxes.device
            and g.dtype == boxes.dtype
            and g.ndim == 2
            and g.size(1) == 5
            for g in images
        )
    )


def _ious(boxes, gt, valid, *, continuous=False):
    batch, count = gt.shape[:2]
    n = boxes.size(1)
    width = n + (-n) % 2048
    if (
        count > 256
        or batch * width * count > 128 * 1024**2
        or batch * (width // 2048) > 65535
    ):
        return None
    coords = F.pad(boxes[..., :4].transpose(1, 2).contiguous(), (0, width - n))
    packed = F.pad(torch.cat((gt[..., :4], valid[..., None].float()), -1), (0, 3))
    result = boxes.new_empty(batch, count, width)
    with torch.npu.device(boxes.device):
        stream = active_stream()
        build_iou()(
            stream,
            coords.data_ptr(),
            packed.data_ptr(),
            result.data_ptr(),
            int(len(boxes) > 1),
            batch,
            width,
            count,
            int(continuous),
        )
    return result[..., :n]


def _match(boxes, gt, valid, regions, matcher):
    assign = getattr(matcher, "assign", None)
    scores = _ious(boxes, gt, valid, continuous=assign is not None)
    if scores is None:
        return None
    if assign is not None:
        return assign(scores)[0]
    best, indices = scores.max(1)
    pos = best > matcher.positive_iou_thresh
    if matcher.allow_low_quality_match:
        low = (scores >= scores.amax(2, keepdim=True) - 1e-3) & valid[..., None]
        if matcher.low_quality_thresh > 0:
            low &= scores > matcher.low_quality_thresh
        pos |= low.any(1)
    matches = torch.where(
        pos, indices, torch.where(best < matcher.negative_iou_thresh, -1, -2)
    )
    if regions is not None:
        for image, ignore in enumerate(regions):
            if ignore is None or not ignore.numel():
                continue
            candidates = boxes[0 if len(boxes) == 1 else image]
            iof = overlap(candidates, ignore, "IoF")
            ignored = iof.amax(1) > matcher.ignore_iou_thresh
            matches[image].masked_fill_(ignored & (matches[image] < 0), -2)
    return matches


@lru_cache(maxsize=8)
def _sampling_streams(device):
    return tuple(torch.npu.Stream(device=device) for _ in range(8))


_COMPACT = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template <HardEvent E>
__aicore__ inline void barrier() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
}
__global__ __aicore__ void pap_compact(GM_ADDR positive, GM_ADDR negative,
                                       GM_ADDR col, GM_ADDR output, uint32_t width) {
    constexpr uint32_t tile = 8192;
    uint32_t id = GetBlockIdx();
    GlobalTensor<uint8_t> valid;
    valid.SetGlobalBuffer((__gm__ uint8_t*)(id % 2 ? negative : positive) + id / 2 * width);
    GlobalTensor<int32_t> src, dst;
    src.SetGlobalBuffer((__gm__ int32_t*)col + (id % 2) * width);
    dst.SetGlobalBuffer((__gm__ int32_t*)output + id * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 12 * tile);
    auto x = ub.Get<uint8_t>();
    auto bits = x[tile];
    auto vals = x[2 * tile].ReinterpretCast<half>();
    auto index = x[4 * tile].ReinterpretCast<int32_t>();
    auto picked = x[8 * tile].ReinterpretCast<int32_t>();
    uint32_t write = 0;
    for (uint32_t start = 0; start < width; start += tile) {
        uint32_t n = min(tile, width - start);
        if (start) barrier<HardEvent::V_MTE2>();
        DataCopy(x,valid[start],n);
        DataCopy(index,src[start],n);
        barrier<HardEvent::MTE2_V>();
        Cast(vals,x,RoundMode::CAST_NONE,n);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits,vals,half(0),CMPMODE::GT,(n+255)/256*256);
        PipeBarrier<PIPE_V>();
        if (start) barrier<HardEvent::MTE3_V>();
        uint64_t count = 0;
        GatherMask(picked,index,bits.ReinterpretCast<uint32_t>(),true,n,{1,1,8,0},count);
        barrier<HardEvent::V_MTE3>();
        if (count && count <= n) {
            DataCopyExtParams copy{1,static_cast<uint32_t>(count*4),0,0,0};
            DataCopyPad(dst[write],picked,copy);
            write += count;
        }
    }
}
extern "C" void compact(void* stream, unsigned char* p, unsigned char* n,
                        unsigned char* idx, unsigned char* out, uint32_t batch, uint32_t width) {
    pap_compact<<<batch*2, nullptr, stream>>>(p,n,idx,out,width);
}
"""


@lru_cache(maxsize=1)
def _build_compact():
    return compile_kernel(
        _COMPACT, "compact", [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 2
    )


def _compact(positive, negative):
    batch, width = positive.shape
    if (
        positive.device.type != "npu"
        or not 0 < batch <= 24
        or not 0 < width <= 131072
        or width % 64
        or not positive.is_contiguous()
        or not negative.is_contiguous()
        or torch.npu.get_device_name(positive.device) != "Ascend910B2C"
    ):
        return None
    import torch_npu

    if any(torch_npu.get_npu_format(x) not in (0, 2) for x in (positive, negative)):
        return None
    kernel = _build_compact()
    if kernel is None:
        return None
    with torch.npu.device(positive.device):
        columns = torch.arange(2 * width, dtype=torch.int32, device=positive.device)
        table = torch.empty(
            (2 * batch, width), dtype=torch.int32, device=positive.device
        )
        kernel(
            active_stream(),
            positive.data_ptr(),
            negative.data_ptr(),
            columns.data_ptr(),
            table.data_ptr(),
            batch,
            width,
        )
        return table


def _sample(matches, sampler):
    # Issue randperm in UP's image/positive/negative order, using the same device RNG.
    pos, neg = matches >= 0, matches == -1
    counts = torch.stack((pos.sum(1), neg.sum(1)), 1).tolist()
    limit = sampler.batch_size
    max_pos = int(limit * sampler.positive_percent)
    sizes = []
    starts = []
    runtime = get_runtime()
    current = torch.npu.current_stream(matches.device)
    streams = _sampling_streams(matches.device)
    issued = 0
    for p, n in counts:
        sizes.append(min(max_pos, p))
        for total, keep in [(p, max_pos), (n, limit - sizes[-1])]:
            if total > keep:
                with torch.npu.stream(streams[issued % len(streams)]):
                    q = runtime.randperm_prefix(total, keep, matches.device)
                    q.record_stream(current)
                issued += 1
            else:
                q = torch.arange(total, device=matches.device)
            starts.append((q, total))
    # Compact the candidate table while independent permutations run. The
    # consumer waits for all the streams before reading the selected indices.
    table = _compact(pos, neg)
    if table is None:
        candidates = torch.cat((pos, neg), 1).nonzero()
    for stream in streams[:issued]:
        current.wait_stream(stream)
    # GatherMask emits positive and negative columns into fixed-width rows.
    # The nonzero fallback uses the same random draws and variable row lengths.
    offset = 0
    indices = []
    width = matches.size(1)
    for q, total in starts:
        indices.append(q + offset)
        offset += total if table is None else width
    linear = torch.cat(indices)
    if table is None:
        return candidates.index_select(0, linear), sizes
    columns = table.view(-1).index_select(0, linear).long()
    return torch.stack((linear // (2 * width), columns), 1), sizes


def rpn_targets(anchors, inputs, matcher, sampler):
    if not _supported(anchors, inputs) or not 0 < sampler.positive_percent < 1:
        return None
    gt, valid = _ground_truth(inputs["gt_bboxes"])
    matches = _match(anchors[None], gt, valid, inputs.get("gt_ignores"), matcher)
    if matches is None:
        return None
    pairs, sizes = _sample(matches, sampler)
    image, column = pairs.unbind(1)
    positive = column < len(anchors)
    b, indices = pairs[positive].unbind(1)
    matched = matches[b, indices]
    cls = torch.full_like(matches, -1)
    labels = torch.zeros_like(column)
    loc = anchors.new_zeros((*matches.shape, 4))
    if len(indices):
        selected = gt[b, matched]
        labels[positive] = selected[:, 4].long().clamp_max(1)
        loc[b, indices] = bbox2offset(anchors[indices], selected[:, :4])
        inputs.setdefault("_pap_targets", {})["rpn"] = (b, selected[:, :4])
    cls[image, column % len(anchors)] = labels
    sampled = cls >= 0
    return (
        cls,
        loc,
        sampled,
        sampled & (matches >= 0),
        list(indices.split(sizes)),
        list(matched.split(sizes)),
    )


def roi_targets(proposals, inputs, matcher, normalize, *, add_gt_as_proposals=True):
    batch = len(inputs["gt_bboxes"])
    if not _supported(proposals, inputs) or len(proposals) % batch:
        return None
    rows = proposals.reshape(batch, -1, proposals.size(1))
    expected = torch.arange(batch, device=rows.device, dtype=rows.dtype)[:, None]
    if not torch.equal(rows[..., 0], expected.expand_as(rows[..., 0])):
        return None
    gt, valid = _ground_truth(inputs["gt_bboxes"])
    boxes = rows[..., 1:5]
    if add_gt_as_proposals:
        boxes = torch.cat((boxes, gt[..., :4]), 1)
    bounds = []
    for info in inputs["image_info"]:
        h, w = info[:2]
        dw, dh = info[6:8] if len(info) > 6 else (0, 0)
        bounds.append([w + dw, h + dh] * 2)
    boxes = torch.minimum(boxes.clamp_min(0), boxes.new_tensor(bounds)[:, None])
    matches = _match(boxes, gt, valid, inputs.get("gt_ignores"), matcher)
    if matches is None:
        return None
    if add_gt_as_proposals:
        matches[:, rows.size(1) :].masked_fill_(~valid, -2)
    pos = matches >= 0
    sizes = pos.sum(1).tolist()
    pairs = torch.cat((pos, matches == -1), 1).nonzero()
    image, column = pairs.unbind(1)
    chosen = boxes[image, column % boxes.size(1)]
    rois = torch.cat((image.float()[:, None], chosen), 1)
    positive = (column < boxes.size(1)).nonzero().flatten()
    b, indices = pairs.index_select(0, positive).unbind(1)
    matched = matches[b, indices]
    pos_boxes = chosen.index_select(0, positive)
    selected = gt[b, matched]
    labels = image.new_zeros(len(image))
    targets = boxes.new_zeros((len(image), 4))
    weights = targets.clone()
    pos_labels = selected[:, 4].long()
    if len(indices):
        inputs.setdefault("_pap_targets", {})["roi"] = (b, selected[:, :4])
        labels[positive] = pos_labels
        delta = bbox2offset(pos_boxes, selected[:, :4])
        targets[positive] = normalize_offset(
            delta, normalize["means"], normalize["stds"]
        )
        weights[positive] = 1
    record = list(
        zip(*(v.split(sizes) for v in (indices, matched, pos_boxes, pos_labels)))
    )
    return record, rois, labels, targets, weights
