"""FP16 YOLO classification with the autocast FP32 logit expression."""

import ctypes
from functools import lru_cache

import torch
from torch import nn

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace { constexpr unsigned K=5120; }
template<bool Back>
__global__ __aicore__ void logits16(GM_ADDR XX,GM_ADDR TT,GM_ADDR GG,GM_ADDR YY,unsigned n){
 GlobalTensor<half> x,t,grad;
 GlobalTensor<float> y,param;
 x.SetGlobalBuffer((__gm__ half*)XX);
 t.SetGlobalBuffer((__gm__ half*)TT);
 y.SetGlobalBuffer((__gm__ float*)YY);
 grad.SetGlobalBuffer((__gm__ half*)YY);
 param.SetGlobalBuffer((__gm__ float*)GG);
 TPipe p; TBuf<TPosition::VECCALC> buf;
 p.InitBuffer(buf,32*K+32);
 auto mem=buf.Get<half>();
 auto a=mem[8*K].ReinterpretCast<float>(),b=a[K],c=b[K],u=c[K];
 float scale=1.f;
 if constexpr(Back){
    auto h=u[K];
    DataCopyExtParams read{1,4,0,0,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.0f};
    DataCopyPad(h,param,read,pad);
    SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);
    scale=h.GetValue(0);
 }
 for(int i=0;i<2;i++)SetFlag<HardEvent::MTE3_MTE2>(i);
 unsigned turn=0;
 for(unsigned pos=GetBlockIdx()*K;pos<n;pos+=GetBlockNum()*K){
    int id=turn++%2;
    auto lhs=mem[id*4*K],rhs=lhs[K],dst=rhs[K];
    unsigned size=n-pos<K?n-pos:K;
    WaitFlag<HardEvent::MTE3_MTE2>(id);
    DataCopy(lhs,x[pos],size);DataCopy(rhs,t[pos],size);
    SetFlag<HardEvent::MTE2_V>(id);WaitFlag<HardEvent::MTE2_V>(id);
    Cast(a,lhs,RoundMode::CAST_NONE,size);
    Cast(b,rhs,RoundMode::CAST_NONE,size);
    Duplicate(u,1.0f,size);
    if constexpr(Back){
        Muls(c,a,-1.0f,size);
        Exp(c,c,size);
        Adds(c,c,1.0f,size);
        Div(a,u,c,size);
        Sub(a,a,b,size);
        Muls(a,a,scale,size);
        Cast(dst,a,RoundMode::CAST_RINT,size);
    }else{
        auto z=dst.ReinterpretCast<float>();
        Abs(c,a,size);
        Muls(c,c,-1.f,size);
        Sub(b,u,b,size);
        Exp(c,c,size);
        Mul(b,b,a,size);
        Muls(a,a,-1.f,size);
        Adds(c,c,1.f,size);
        Maxs(a,a,0.f,size);
        Ln(c,c,size);
        Add(a,a,c,size);
        Add(z,b,a,size);
    }
    SetFlag<HardEvent::V_MTE3>(id);WaitFlag<HardEvent::V_MTE3>(id);
    if constexpr(Back)DataCopy(grad[pos],dst,size);
    else DataCopy(y[pos],dst.ReinterpretCast<float>(),size);
    SetFlag<HardEvent::MTE3_MTE2>(id);
 }
 for(int i=0;i<2;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void logits(void* st,unsigned char*x,unsigned char*t,unsigned char*g,unsigned char*y,unsigned n){
 if(n%16||n>=0x7ff00000u||!n)return;
 if(g)logits16<true><<<48,nullptr,st>>>(x,t,g,y,n);
 else logits16<false><<<48,nullptr,st>>>(x,t,g,y,n);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(_SOURCE, "logits", [ctypes.c_void_p] * 5 + [ctypes.c_uint32])


def _apply(scores, targets, incoming=None):
    dtype = torch.float32 if incoming is None else scores.dtype
    output = torch.empty_like(scores, dtype=dtype)
    with torch.npu.device(scores.device):
        _build()(
            active_stream(),
            scores.data_ptr(),
            targets.data_ptr(),
            None if incoming is None else incoming.data_ptr(),
            output.data_ptr(),
            scores.numel(),
        )
    return output


class _Logits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, targets):
        ctx.save_for_backward(scores, targets)
        return _apply(scores, targets).sum()

    @staticmethod
    def backward(ctx, grad):
        scores, targets = ctx.saved_tensors
        if torch.is_grad_enabled():
            return ((scores.float().sigmoid() - targets.float()) * grad).half(), None
        return _apply(scores, targets, grad), None


def classification_loss(bce, scores, targets):
    # Autocast normally expands both inputs to float and casts the score
    # gradient back to half. Keep the two expanded arrays in local memory.
    if (
        type(bce) is nn.BCEWithLogitsLoss
        and getattr(bce.forward, "__func__", None) is nn.BCEWithLogitsLoss.forward
        and bce.reduction == "none"
        and bce.weight is None
        and bce.pos_weight is None
        and not (
            bce._forward_hooks
            or bce._forward_pre_hooks
            or bce._backward_hooks
            or bce._backward_pre_hooks
        )
        and scores.device.type == "npu"
        and scores.device == targets.device
        and torch.is_autocast_enabled("npu")
        and scores.dtype == targets.dtype == torch.float16
        and not targets.requires_grad
        and scores.shape == targets.shape
        and scores.ndim == 3
        and scores.shape[1:] == (8400, 80)
        and 0 < scores.size(0) <= 64
        and scores.is_contiguous()
        and targets.is_contiguous()
        and scores.data_ptr() % 32 == targets.data_ptr() % 32 == 0
    ):
        import torch_npu

        if (
            all(torch_npu.get_npu_format(t) in (0, 2) for t in (scores, targets))
            and _build() is not None
        ):
            return _Logits.apply(scores, targets)
    return bce(scores, targets).sum()
