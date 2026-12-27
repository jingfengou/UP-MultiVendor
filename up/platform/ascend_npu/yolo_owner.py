"""Resolve overlapping task-aligned candidates for the 640-pixel YOLO26s recipe."""

import ctypes
from functools import lru_cache

import torch

from up.tasks.det.plugins.yolo26.models.loss import xywh_to_xyxy

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
template <HardEvent E>
__aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__global__ __aicore__ void yolo_owner(GM_ADDR slot,GM_ADDR iou,GM_ADDR owner,
                                      uint32_t count,uint32_t k) {
    constexpr uint32_t W=8400,P=8448;
    uint32_t n=GetBlockIdx();
    GlobalTensor<float> overlaps,out;
    GlobalTensor<int32_t> cols;
    overlaps.SetGlobalBuffer((__gm__ float*)iou+n*count*W);
    cols.SetGlobalBuffer((__gm__ int32_t*)slot+n*count*k);
    out.SetGlobalBuffer((__gm__ float*)owner+n*W);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> mem;
    pipe.InitBuffer(mem,P*16+P/8+10240);
    auto best=mem.Get<float>();
    auto arg=best[P];
    auto cur=best[2*P];
    auto dest=best[3*P];
    auto mask=best[4*P].ReinterpretCast<uint8_t>();
    auto ids=mask[P/8].ReinterpretCast<int32_t>();
    Duplicate(dest,0.f,P);
    Duplicate(arg,1.f,P);
    Duplicate(cur,0.f,P);
    Duplicate(best[8384],0.f,64);
    fence<HardEvent::V_MTE2>();
    DataCopyExtParams copy{1,uint32_t(count*k*4),0,0,0};
    DataCopyPadExtParams<int32_t> pad{false,0,0,0};
    DataCopyPad(ids,cols,copy,pad);
    DataCopy(best,overlaps,W);
    fence<HardEvent::MTE2_V>();
    PipeBarrier<PIPE_V>();
    // The first maximum over *all* targets wins a collision, including ties.
    for(uint32_t g=1;g<count;++g){
        fence<HardEvent::V_MTE2>();
        DataCopy(cur,overlaps[g*W],W);
        fence<HardEvent::MTE2_V>();
        Compare(mask,best,cur,CMPMODE::GE,P);
        PipeBarrier<PIPE_V>();
        Select(arg,mask,arg,float(int32_t(g+1)),SELMODE::VSEL_TENSOR_SCALAR_MODE,P);
        Max(best,best,cur,W);
        PipeBarrier<PIPE_V>();
    }
    fence<HardEvent::V_S>();
    fence<HardEvent::MTE2_S>();
    // Zero is background. Positive owners are one-based.
    for (uint32_t i=0;i<count*k;++i) {
        int32_t x=ids.GetValue(i);
        if(uint32_t(x)<W) {
            float prev=dest.GetValue(x);
            dest.SetValue(x,prev>0.f ? arg.GetValue(x) : float(int32_t(i/k+1)));
        }
    }
    fence<HardEvent::S_MTE3>();
    fence<HardEvent::V_MTE3>();
    DataCopy(out,dest,W);
}
extern "C" void resolve(void* stream,unsigned char* slot,unsigned char* iou,unsigned char* out,uint32_t n,uint32_t count,uint32_t k) {
    yolo_owner<<<n,nullptr,stream>>>(slot,iou,out,count,k);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _SOURCE, "resolve", [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 3
    )


def _resolve(slots, overlaps):
    import torch_npu

    batch, count, anchors = overlaps.shape
    columns = slots.int().contiguous()
    owner = overlaps.new_empty((batch, anchors))
    if any(
        t.dtype != dtype
        or not t.is_contiguous()
        or torch_npu.get_npu_format(t) not in (0, 2)
        for t, dtype in (
            (columns, torch.int32),
            (overlaps, torch.float32),
            (owner, torch.float32),
        )
    ):
        return None
    with torch.npu.device(overlaps.device):
        _kernel()(
            active_stream(),
            columns.data_ptr(),
            overlaps.data_ptr(),
            owner.data_ptr(),
            batch,
            count,
            columns.size(2),
        )
    return owner


def assign(criterion, scores, boxes, anchors, labels, targets, valid, *, compact=False):
    batch, count = targets.shape[:2]
    if (
        scores.device.type != "npu"
        or not 0 < batch <= 48
        or not 0 < count <= 256
        or boxes.shape != (batch, 8400, 4)
        or targets.shape != (batch, count, 4)
        or anchors.shape != (8400, 2)
        or targets.dtype != torch.float32
        or boxes.dtype != torch.float32
        or any(
            t.device != scores.device for t in (boxes, anchors, labels, targets, valid)
        )
        or criterion.topk not in (5, 10)
        or criterion.final_topk not in (1, criterion.topk)
        or torch.are_deterministic_algorithms_enabled()
        or torch.npu.get_device_name(scores.device) != "Ascend910B2C"
        or _kernel() is None
    ):
        return None
    # Calculate the candidate geometry with the same operations as UP.
    left, right = targets.chunk(2, -1)
    centers = (left + right) / 2
    sizes = right - left
    sizes = torch.where(
        ((sizes < criterion.strides[0]) * valid).bool(),
        criterion.strides[1] * criterion.stride_ratio,
        sizes,
    )
    expanded = xywh_to_xyxy(torch.cat((centers, sizes), -1))
    ids = labels.squeeze(-1).long().clamp(min=0)
    inside, iou, metric = criterion._sparse_metrics(
        scores, boxes, anchors, ids, targets, valid, expanded
    )
    # Retain torch.topk for the native tie ordering, even for zero metrics.
    slots = metric.topk(criterion.topk, dim=-1).indices
    eligible = inside.gather(2, slots).bool() & valid.bool()
    out = _resolve(slots.masked_fill(~eligible, -1), iou)
    if out is None:
        return None
    active = out > 0
    owner = (out - 1).clamp_min(0).long()
    ordinal = torch.arange(
        1, count + 1, device=metric.device, dtype=torch.float32
    ).view(1, count, 1)
    chosen = ordinal == out[:, None]
    values = metric * chosen
    if criterion.final_topk == 1:
        best = values.topk(1, dim=2).indices.squeeze(-1)
        active.logical_and_(
            best.gather(1, owner) == torch.arange(8400, device=metric.device)
        )
        owner.masked_fill_(~active, 0)
        # At most one positive per target remains, so its two maxima are local.
        val = metric.gather(1, owner[:, None]).squeeze(1) * active
        overlap = iou.gather(1, owner[:, None]).squeeze(1)
        weights = val * overlap / (val + criterion.eps)
    else:
        best_value = values.amax(2)
        best_iou = (iou * chosen).amax(2)
        weights = (
            values.amax(1)
            * best_iou.gather(1, owner)
            / (best_value.gather(1, owner) + criterion.eps)
        )
    index = owner + torch.arange(batch, device=metric.device)[:, None] * count
    flat = index.flatten().int()
    target_labels = ids.flatten().index_select(0, flat).view_as(owner)
    target_scores = metric.new_zeros((batch, 8400, criterion.classes))
    target_scores.scatter_(2, target_labels.unsqueeze(-1), weights.unsqueeze(-1))
    if compact:
        # Each row has just one class entry. Keep its weight and map only
        # foreground anchors to box coordinates in the loss.
        return flat, target_scores, active, weights
    target_boxes = targets.reshape(-1, 4).index_select(0, flat).view(batch, 8400, 4)
    return target_boxes, target_scores, active
