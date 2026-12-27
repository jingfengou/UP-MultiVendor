"""Ascend FP32 decoding and aligned box quality for training PAP."""

import ctypes
from functools import lru_cache, partial

import torch

from up.tasks.det.models.losses.parameterized_ap import scale_gradient
from up.tasks.det.plugins.pap.postprocess import (
    PAPBboxPost,
    PAPRPNPost,
    _decoded_quality,
    unnormalize_offset,
)
from up.utils.general.global_flag import ALIGNED_FLAG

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
__global__ __aicore__ void pap_quality(GM_ADDR src,GM_ADDR tgt,GM_ADDR anchor,GM_ADDR dout,GM_ADDR result,
                                         unsigned count,unsigned stride) {
    unsigned base=GetBlockIdx()*L;
    if(base>=count)return;
    unsigned n=count-base<L?count-base:L;
    GlobalTensor<float> x,y,grad,z,basebox;
    basebox.SetGlobalBuffer((__gm__ float*)anchor);
    x.SetGlobalBuffer((__gm__ float*)src);
    y.SetGlobalBuffer((__gm__ float*)tgt);
    grad.SetGlobalBuffer((__gm__ float*)dout);
    z.SetGlobalBuffer((__gm__ float*)result);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,L*72*4);
    auto mem=buf.Get<float>();
    // Split offsets, XYXY targets and the corresponding proposal coordinates.
    auto a=mem[8*L],b=mem[12*L],r=mem[16*L],s=mem[20*L];
    auto wh=mem[24*L],outer=mem[26*L],raw=mem[28*L],enc=mem[30*L];
    auto inter=mem[32*L],un=mem[33*L],area=mem[34*L],iou=mem[35*L],diff=mem[36*L];
    auto u=mem[37*L],v=mem[38*L],t=mem[39*L],q=mem[40*L],ok=mem[41*L];
    auto ids=mem[42*L].ReinterpretCast<int32_t>();
    auto bits=mem[43*L].ReinterpretCast<uint8_t>();
    auto ref=mem[57*L],size=mem[61*L],ratio=mem[63*L],d=mem[65*L];
    constexpr float cap=4.135166556742356f;
    auto g=mem[44*L],output=mem[45*L];
    DataCopyExtParams block{1,n*16,0,0,0};
    DataCopyExtParams row{1,n*4,0,0,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.f};
    if(n<L) {
        Duplicate(mem,1.f,8*L);
        Duplicate(ref,1.f,4*L);
        if constexpr(Back) Duplicate(g,0.f,L);
        fence<HardEvent::V_MTE2>();
    }
    DataCopyPad(ref,basebox[base*4],block,pad);
    DataCopyPad(mem,x[base*4],block,pad);
    DataCopyPad(mem[4*L],y[base*4],block,pad);
    if constexpr(Back) DataCopyPad(g,grad[base],row,pad);
    CreateVecIndex(ids,0,L);
    ShiftLeft(ids,ids,static_cast<int32_t>(4),L);
    Duplicate(ok,1.f,L);
    fence<HardEvent::MTE2_V>();
    for(int k=0;k<4;k++){
        Gather(a[k*L],mem,ids.ReinterpretCast<uint32_t>(),4*k,L);
        Gather(s[k*L],mem[4*L],ids.ReinterpretCast<uint32_t>(),4*k,L);
        Gather(d[k*L],ref,ids.ReinterpretCast<uint32_t>(),4*k,L);
    }
    // Keep the original center to corner conversion before forming distances.
    for(int j=0;j<2*L;j+=L){
        Sub(size[j],d[2*L+j],d[j],L);
        Muls(u,size[j],.5f,L);Add(v,d[j],u,L);
        Mul(t,a[j],size[j],L);Add(v,t,v,L);
        Mins(u,a[2*L+j],cap,L);
        Exp(ratio[j],u,L);Mul(t,ratio[j],size[j],L);
        Muls(u,t,.5f,L);
        Sub(r[j],v,u,L);Add(r[j+2*L],v,u,L);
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
        CompareScalar(bits,un,1.e-7f,CMPMODE::GE,L);
        Select(ok,bits,ok,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
        CompareScalar(bits,area,1.e-7f,CMPMODE::GE,L);
        Select(ok,bits,ok,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
        Sub(output,iou,diff,L);Adds(output,output,1.f,L);Muls(output,output,.5f,L);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(z[base],output,row);
        DataCopyPad(z[base+stride],ok,row);
    }else{
        auto di=mem[49*L],du=mem[50*L],da=mem[51*L],lo=mem[52*L],hi=mem[53*L];
        auto gs=mem[54*L],gi=mem[55*L],ge=mem[56*L];
        // g is the derivative of intersection/union - (enclosure-union)/enclosure.
        // Propagate through the two quotients before combining corner gradients.
        Muls(g,g,.5f,L);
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
            Add(t,u,v,L);
            Mul(output[j],output[j],size[j],L);
            Mul(u,t,size[j],L);Mul(t,u,ratio[j],L);
            CompareScalar(bits,a[2*L+j],cap,CMPMODE::LE,L);
            Select(output[2*L+j],bits,t,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,L);
        }
        fence<HardEvent::V_MTE3>();
        for(int k=0;k<4;k++)DataCopyPad(z[base+k*stride],output[k*L],row);
    }
}
extern "C" void pap_decoded(void* st,unsigned char* anchor,unsigned char* a,unsigned char* b,unsigned char* g,unsigned char* z,
                     unsigned n,unsigned stride) {
    if(!n || n>1048576 || stride<n)return;
    if(g)pap_quality<true><<<(n+L-1)/L,nullptr,st>>>(a,b,anchor,g,z,n,stride);
    else pap_quality<false><<<(n+L-1)/L,nullptr,st>>>(a,b,anchor,a,z,n,stride);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(
        _SOURCE, "pap_decoded", [ctypes.c_void_p] * 6 + [ctypes.c_uint] * 2
    )


def _launch(b, x, y, grad=None):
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
            b.data_ptr(),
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
    def forward(ctx, b, x, y):
        ctx.save_for_backward(b, x, y)
        scores, valid = _launch(b, x, y)
        ctx.mark_non_differentiable(valid)
        return scores, valid

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, unused):
        b, x, y = ctx.saved_tensors
        return None, _launch(b, x, y, grad).transpose(0, 1).contiguous(), None


def decoded(boxes, offsets, target, normalization, kind):
    def standard():
        return _decoded_quality(boxes, offsets, target, normalization, kind)

    if (
        kind != "giou"
        or ALIGNED_FLAG.offset != 0
        or boxes.requires_grad
        or target.requires_grad
        or offsets.device.type != "npu"
        or boxes.ndim != 2
        or boxes.size(1) != 4
        or not 0 < len(boxes) <= 65536
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or any(
            v.device != offsets.device
            or v.dtype != torch.float32
            or v.shape != boxes.shape
            for v in (boxes, offsets, target)
        )
        or _build() is None
    ):
        return standard()
    delta = unnormalize_offset(offsets, normalization["means"], normalization["stds"])
    if delta.shape != boxes.shape or delta.dtype != boxes.dtype:
        return standard()
    args = (boxes.contiguous(), delta.contiguous(), target.contiguous())
    if any(not _plain_grid(q) for q in args):
        return standard()
    result, valid = _Aligned.apply(*args)
    # The reference clamps tiny areas. Do not use the fused gradient for them.
    if not valid.all():
        return standard()
    return result


def _rpn(module, targets, predictions, data, anchors):
    positives = data.get("_pap_targets", {}).get("rpn")
    if (
        positives is None
        or not module.training
        or module.reg_input != "giou"
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or not any(t.numel() for t in targets[4])
        or not predictions
        or predictions[0][1].device.type != "npu"
    ):
        return PAPRPNPost._loss(module, targets, predictions, data, anchors)
    images, target = positives
    cls = torch.cat([v[0] for v in predictions], 1)
    loc = scale_gradient(torch.cat([v[1] for v in predictions], 1), module.reg_weight)
    n, count, _ = loc.shape
    indices = torch.cat(targets[4])
    positions = indices + images * count
    scores = decoded(
        torch.cat(anchors)[indices],
        loc.reshape(-1, 4)[positions],
        target,
        module.bbox_normalize,
        module.reg_input,
    )
    quality = loc.new_zeros((n * count,))
    quality[positions] = scores
    value = module.pap_loss(cls, targets[0][..., None], quality.view(n, count, 1))
    return {f"{module.prefix}.pap_loss": value + loc.sum() * 0}


def _roi(module, data, rois, cls, loc):
    cache = data.get("_pap_targets", {}).get("roi")
    if (
        cache is None
        or not module.training
        or module.reg_input != "giou"
        or cls.device.type != "npu"
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or loc.numel() != cls.numel() * 4
    ):
        return PAPBboxPost._loss(module, data, rois, cls, loc)
    labels = data["cls_target"]
    pos = (labels > 0).nonzero().flatten()
    if not pos.numel():
        return PAPBboxPost._loss(module, data, rois, cls, loc)
    indices = labels[pos] - 1
    if (indices >= cls.size(-1)).any():
        raise ValueError("PAP received a class label outside the sigmoid head")
    targets = torch.zeros_like(cls, dtype=torch.float32)
    targets.masked_fill_((labels < 0)[:, None], -1)
    targets[pos, indices] = 1
    flat = pos * cls.size(-1) + indices
    selected = scale_gradient(
        loc.reshape(-1, 4).index_select(0, flat), module.reg_weight
    )
    value = decoded(
        rois[pos, 1:5],
        selected,
        cache[1],
        module.cfg["bbox_normalize"],
        module.reg_input,
    )
    quality = torch.zeros_like(targets)
    quality[pos, indices] = value
    data.pop("_pap_targets", None)
    loss = module.pap_loss(cls, targets, quality)
    return {
        "sample_record": data["sample_record"],
        "BboxNet.pap_loss": loss + loc.sum() * 0,
    }


def optimize_quality(module):
    for kind, adapter in ((PAPRPNPost, _rpn), (PAPBboxPost, _roi)):
        if (
            type(module) is kind
            and getattr(module._loss, "__func__", None) is kind._loss
            and _build() is not None
        ):
            module._loss = partial(adapter, module)
