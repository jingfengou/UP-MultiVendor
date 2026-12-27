"""Aligned FP32 GIoU for the six loss calls in the 910B2C DETR recipe."""

import ctypes
from functools import lru_cache, partial

import torch
from torch.nn import functional as F

from up.tasks.det.plugins.detr.official.detr import SetCriterion

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
// A vector core owns a disjoint group of boxes. Only complete rows are
// copied back, including the last short group.
constexpr int L=256;
using Lane=LocalTensor<float>;
using Bits=LocalTensor<uint8_t>;
template<HardEvent E>
__aicore__ inline void fence(){ SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }
// torch.minimum and torch.maximum split the derivative equally at ties.
__aicore__ inline void half_if_tied(const Lane& out,const Lane& diff,const Lane& g,const Lane& tmp,const Bits& bits) {
    CompareScalar(bits,diff,0.0f,CMPMODE::EQ,L);
    Muls(tmp,g,0.5f,L);
    Select(out,bits,tmp,g,SELMODE::VSEL_TENSOR_TENSOR_MODE,L);
    CompareScalar(bits,diff,0.0f,CMPMODE::GE,L);
    Select(out,bits,out,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
}
}
template<bool Back>
__global__ __aicore__ void detr_aligned(GM_ADDR src,GM_ADDR tgt,GM_ADDR dout,GM_ADDR result,
                                         unsigned count,unsigned stride) {
    unsigned base=GetBlockIdx()*L;
    if(base>=count)return;
    unsigned n=count-base<L?count-base:L;
    GlobalTensor<float> x,y,grad,z;
    x.SetGlobalBuffer((__gm__ float*)src);
    y.SetGlobalBuffer((__gm__ float*)tgt);
    grad.SetGlobalBuffer((__gm__ float*)dout);
    z.SetGlobalBuffer((__gm__ float*)result);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,L*72*4);
    auto mem=buf.Get<float>();
    // Local channel vectors follow the two interleaved (cx, cy, w, h) inputs.
    auto a=mem[8*L],b=mem[12*L],r=mem[16*L],s=mem[20*L];
    auto wh=mem[24*L],outer=mem[26*L],raw=mem[28*L],enc=mem[30*L];
    auto inter=mem[32*L],un=mem[33*L],area=mem[34*L],iou=mem[35*L],diff=mem[36*L];
    auto u=mem[37*L],v=mem[38*L],t=mem[39*L],q=mem[40*L],ok=mem[41*L];
    auto ids=mem[42*L].ReinterpretCast<int32_t>();
    auto bits=mem[43*L].ReinterpretCast<uint8_t>();
    auto g=mem[44*L],output=mem[45*L];
    DataCopyExtParams block{1,n*16,0,0,0};
    DataCopyExtParams row{1,n*4,0,0,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.f};
    if(n<L) {
        Duplicate(mem,1.f,8*L);
        if constexpr(Back) Duplicate(g,0.f,L);
        fence<HardEvent::V_MTE2>();
    }
    DataCopyPad(mem,x[base*4],block,pad);
    DataCopyPad(mem[4*L],y[base*4],block,pad);
    if constexpr(Back) DataCopyPad(g,grad[base],row,pad);
    CreateVecIndex(ids,0,L);
    ShiftLeft(ids,ids,static_cast<int32_t>(4),L);
    Duplicate(ok,1.f,L);
    fence<HardEvent::MTE2_V>();
    for(int k=0;k<4;k++){
        Gather(a[k*L],mem,ids.ReinterpretCast<uint32_t>(),4*k,L);
        Gather(b[k*L],mem[4*L],ids.ReinterpretCast<uint32_t>(),4*k,L);
    }
    // Keep the original center to corner conversion before forming distances.
    for(int j=0;j<2*L;j+=L){
        Muls(u,a[2*L+j],.5f,L);
        Muls(v,b[2*L+j],.5f,L);
        Sub(r[j],a[j],u,L);Add(r[j+2*L],a[j],u,L);
        Sub(s[j],b[j],v,L);Add(s[j+2*L],b[j],v,L);
        Sub(a[j],r[j+2*L],r[j],L);
        Sub(b[j],s[j+2*L],s[j],L);
        if constexpr(!Back){
            CompareScalar(bits,a[j],0.f,CMPMODE::GT,L);
            Select(ok,bits,ok,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
            CompareScalar(bits,b[j],0.f,CMPMODE::GT,L);
            Select(ok,bits,ok,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
        }
        Min(u,r[2*L+j],s[2*L+j],L);Max(v,r[j],s[j],L);
        Sub(raw[j],u,v,L);Maxs(wh[j],raw[j],0.f,L);
        Max(u,r[2*L+j],s[2*L+j],L);Min(v,r[j],s[j],L);
        Sub(enc[j],u,v,L);Maxs(outer[j],enc[j],0.f,L);
    }
    Mul(u,a,a[L],L);Mul(v,b,b[L],L);
    Mul(inter,wh,wh[L],L);Mul(area,outer,outer[L],L);
    Add(t,u,v,L);Sub(un,t,inter,L);
    Div(iou,inter,un,L);
    Sub(u,area,un,L);Div(diff,u,area,L);
    if constexpr(!Back){
        Sub(output,iou,diff,L);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(z[base],output,row);
        DataCopyPad(z[base+stride],ok,row);
    }else{
        auto di=mem[49*L],du=mem[50*L],da=mem[51*L],lo=mem[52*L],hi=mem[53*L];
        auto gs=mem[54*L],gi=mem[55*L],ge=mem[56*L];
        // g is the derivative of intersection/union - (enclosure-union)/enclosure.
        // Propagate through the two quotients before combining corner gradients.
        Div(u,g,area,L); Div(v,iou,un,L); Mul(t,v,g,L);
        Sub(du,u,t,L); Div(v,g,un,L); Sub(di,v,du,L);
        Div(v,diff,area,L); Mul(t,v,g,L); Sub(da,t,u,L);
        for(int j=0;j<2*L;j+=L){
            Mul(gs,du,a[L-j],L);
            Mul(gi,di,wh[L-j],L);
            Mul(ge,da,outer[L-j],L);
            // clamp_min propagates the incoming gradient at zero.
            CompareScalar(bits,raw[j],0.f,CMPMODE::GE,L);
            Select(gi,bits,gi,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
            CompareScalar(bits,enc[j],0.f,CMPMODE::GE,L);
            Select(ge,bits,ge,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
            Sub(u,r[j],s[j],L);
            Sub(v,s[j],r[j],L);
            half_if_tied(lo,u,gi,t,bits);
            half_if_tied(q,v,ge,t,bits);
            Add(lo,q,lo,L);Add(lo,lo,gs,L);
            Sub(u,s[2*L+j],r[2*L+j],L);
            Sub(v,r[2*L+j],s[2*L+j],L);
            half_if_tied(hi,u,gi,t,bits);
            half_if_tied(q,v,ge,t,bits);
            Add(hi,q,hi,L);Add(hi,hi,gs,L);
            Sub(output[j],hi,lo,L);
            Muls(u,hi,.5f,L);Muls(v,lo,.5f,L);
            Add(output[2*L+j],u,v,L);
        }
        fence<HardEvent::V_MTE3>();
        for(int k=0;k<4;k++)DataCopyPad(z[base+k*stride],output[k*L],row);
    }
}
extern "C" void giou(void* st,unsigned char* a,unsigned char* b,unsigned char* g,unsigned char* z,
                     unsigned n,unsigned stride) {
    if(!n || n>800 || stride<n)return;
    if(g)detr_aligned<true><<<(n+L-1)/L,nullptr,st>>>(a,b,g,z,n,stride);
    else detr_aligned<false><<<(n+L-1)/L,nullptr,st>>>(a,b,a,z,n,stride);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(_SOURCE, "giou", [ctypes.c_void_p] * 5 + [ctypes.c_uint] * 2)


def _launch(x, y, grad=None):
    n = len(x)
    stride = (n + 7) // 8 * 8
    out = x.new_empty((4 if grad is not None else 2, stride))
    if grad is not None:
        grad = grad.reshape(-1).contiguous()
        if not _plain_grid(grad):
            grad = grad.clone()
        if (
            grad.dtype != torch.float32
            or grad.device != x.device
            or grad.numel() != n
            or not _plain_grid(grad)
        ):
            raise ValueError("Expected an FP32 gradient for each matched pair")
    if not _plain_grid(out):
        raise ValueError("GIoU requires a planar result buffer")
    with torch.npu.device(x.device):
        _build()(
            active_stream(),
            x.data_ptr(),
            y.data_ptr(),
            grad.data_ptr() if grad is not None else None,
            out.data_ptr(),
            n,
            stride,
        )
    return out[:, :n]


class _Aligned(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        scores, valid = _launch(x, y)
        ctx.mark_non_differentiable(valid)
        return scores, valid

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, unused):
        x, y = ctx.saved_tensors
        return _launch(x, y, grad).transpose(0, 1).contiguous(), None


def _gather(src, targets, indices):
    # Each CPU assignment is local to one image. Combine the indices into one
    # transfer without reordering queries or targets within any image.
    rows, truth = [], []
    offset = 0
    for i, (target, (p, q)) in enumerate(zip(targets, indices, strict=True)):
        rows.append(p + i * src.size(1))
        truth.append(q + offset)
        offset += len(target["boxes"])
    ids = torch.stack((torch.cat(rows), torch.cat(truth))).to(src.device)
    x = src.flatten(0, 1).index_select(0, ids[0])
    y = torch.cat([t["boxes"] for t in targets]).index_select(0, ids[1])
    return x, y


def _boxes(criterion, outputs, targets, indices, num_boxes):
    src = outputs["pred_boxes"]

    def fallback():
        return SetCriterion.loss_boxes(criterion, outputs, targets, indices, num_boxes)

    if (
        not criterion.training
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or src.device.type != "npu"
        or src.dtype != torch.float32
        or src.ndim != 3
        or src.shape[1:] != (100, 4)
        or not 0 < len(src) == len(targets) == len(indices) <= 8
        or any(
            box.device != src.device
            or box.dtype != src.dtype
            or box.ndim != 2
            or box.size(1) != 4
            or box.requires_grad
            for box in (t["boxes"] for t in targets)
        )
        or any(
            v.device.type != "cpu" or v.dtype != torch.long or v.ndim != 1
            for pair in indices
            for v in pair
        )
        or not 0 < sum(len(p) for p, _ in indices) <= 800
        or any(len(p) != len(q) for p, q in indices)
    ):
        return fallback()
    x, y = _gather(src, targets, indices)
    if x.shape != y.shape or not all(
        t.is_contiguous() and _plain_grid(t) for t in (x, y)
    ):
        return fallback()
    giou, valid = _Aligned.apply(x, y)
    # Degenerate boxes retain the reference checks and division behavior.
    if not valid.all():
        return fallback()
    return {
        "loss_bbox": F.l1_loss(x, y, reduction="none").sum() / num_boxes,
        "loss_giou": (1 - giou).sum() / num_boxes,
    }


def optimize_giou(criterion):
    if (
        type(criterion) is SetCriterion
        and getattr(criterion.loss_boxes, "__func__", None) is SetCriterion.loss_boxes
        and _build() is not None
    ):
        criterion.loss_boxes = partial(_boxes, criterion)
