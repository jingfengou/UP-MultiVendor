"""Fused SiLU and batch normalization gradients for the large YOLO26s feature maps."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.yolo26.models.blocks import Conv, DWConv

from .compiler import active_stream, compile_kernel
from .yolo_channels import _blocked, _empty, _training

# Each work item consumes 400 contiguous pixels of a 16-channel group.
# Round the activation gradient to half just as the separate SiLU backward
# does. Both reductions and the normalization arithmetic stay in float.
_REDUCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<int Rows> __aicore__ inline void sum16(LocalTensor<float> x) {
    if constexpr(Rows>1){
        constexpr unsigned n=Rows==25?16:Rows/2;
        Add(x,x,x[16*n],16*(Rows-n));
        sum16<n>(x);
    }
}
}
__global__ __aicore__ void bn_silu(GM_ADDR X,GM_ADDR Y,GM_ADDR G,GM_ADDR M,GM_ADDR V,GM_ADDR Z,GM_ADDR P,
                                    unsigned batch,unsigned c,unsigned area,float eps) {
    constexpr unsigned R=400,L=R*16;
    TPipe pipe;
    TBuf<TPosition::VECCALC> tmp;
    pipe.InitBuffer(tmp,(7*L+2*128+1536)*4);
    auto mem=tmp.Get<float>();
    auto a=mem[0],t=mem[L],f=mem[L*2],u=mem[3*L];
    auto pics=mem[L*4].ReinterpretCast<half>();
    auto sum=mem[L*7],mu=sum[256],iv=mu[512],one=iv[512];
    GlobalTensor<half> x,y,g,z;
    GlobalTensor<float> m,v,p;
    x.SetGlobalBuffer((__gm__ half*)X);
    y.SetGlobalBuffer((__gm__ half*)Y);
    g.SetGlobalBuffer((__gm__ half*)G);
    z.SetGlobalBuffer((__gm__ half*)Z);
    m.SetGlobalBuffer((__gm__ float*)M);
    v.SetGlobalBuffer((__gm__ float*)V);
    p.SetGlobalBuffer((__gm__ float*)P);
    DataCopy(mu,m,c);
    DataCopy(iv,v,c);
    SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
    Adds(iv,iv,eps,c);
    Sqrt(iv,iv,c);
    // Reuse a 64-lane vector of ones instead of filling a full activation tile.
    Duplicate(one,1.f,512);
    Div(iv,one,iv,c);
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    // Repeat one 16-channel vector into four adjacent 64-byte segments.
    UnaryRepeatParams spread(1,1,2,0);
    unsigned turn=0,jobs=batch*(area/R)*(c/16);
    for(unsigned i=GetBlockIdx();i<jobs;i+=GetBlockNum()){
        unsigned channel=(i/(area/R))%(c/16)*16;
        unsigned r=i%(area/R);
        unsigned b=i/((area/R)*(c/16));
        int id=(turn++)&1;
        auto pre=pics[3*L*id],post=pre[L],up=post[L];
        auto ab=sum[id*128]; auto mb=ab[64];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        // Start the sigmoid while loading the input and the upstream gradient.
        DataCopy(post,y[i*L],L);
        SetFlag<HardEvent::MTE2_V>(id);WaitFlag<HardEvent::MTE2_V>(id);
        DataCopy(up,g[i*L],L);
        DataCopy(pre,x[i*L],L);
        SetFlag<HardEvent::MTE2_V>(id);
        Cast(a,post,RoundMode::CAST_NONE,L);
        Muls(t,a,-1.f,L);
        Exp(t,t,L);
        Adds(t,t,1.f,L);
        BinaryRepeatParams rep(1,1,1,8,0,8);
        Div(t,one,t,64,L/64,rep);
        Sub(u,one,t,64,L/64,rep);
        WaitFlag<HardEvent::MTE2_V>(id);
        Cast(f,up,RoundMode::CAST_NONE,L);
        Mul(u,a,u,L);
        Adds(u,u,1.f,L);
        Mul(t,t,u,L);
        Mul(f,f,t,L);
        Cast(post,f,RoundMode::CAST_RINT,L);
        Cast(a,pre,RoundMode::CAST_NONE,L);
        Cast(f,post,RoundMode::CAST_NONE,L);
        Adds(mb,mu[channel],0.f,16,4,spread);
        BinaryRepeatParams stride(1,1,1,8,8,0);
        Sub(a,a,mb,64,L/64,stride);
        Adds(mb,iv[channel],0.f,16,4,spread);
        Mul(a,a,mb,64,L/64,stride);
        Mul(a,a,f,L);
        sum16<R>(a);
        sum16<R>(f);
        Adds(ab,a,0.f,16);Adds(ab[16],f,0.f,16);
        SetFlag<HardEvent::V_MTE3>(id);WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(z[i*L],post,L);
        unsigned dst=(b*(area/R)+r)*c+channel;
        DataCopy(p[dst],ab,16);
        DataCopy(p[batch*(area/R)*c+dst],ab[16],16);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void silu_weight(void* st,unsigned char* x,unsigned char* y,unsigned char* g,
    unsigned char* mean,unsigned char* var,unsigned char* z,unsigned char* partial,unsigned n,unsigned c,unsigned area,float eps){
    if(n>0&&c<=512&&c%16==0&&area>=400&&area%400==0)
        bn_silu<<<48,nullptr,st>>>(x,y,g,mean,var,z,partial,n,c,area,eps);
}
"""

_DX = r"""
#include "kernel_operator.h"
using namespace AscendC;
__global__ __aicore__ void bn_silu_dx(GM_ADDR X,GM_ADDR G,GM_ADDR Mean,GM_ADDR Variance,GM_ADDR W,
           GM_ADDR DW,GM_ADDR DB,GM_ADDR Out,unsigned n,unsigned c,unsigned area,float eps){
    constexpr unsigned L=6400;
    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem,(4*L+512*7+3*64)*4);
    auto a=mem.Get<float>();
    auto b=a[L],mu=a[L*2],std=mu[512],scale=std[512],dw=scale[512],db=dw[512];
    auto u=db[512],v=u[512],r=v[512],s=r[64],t=s[64];
    auto data=t[64].ReinterpretCast<half>();
    GlobalTensor<float> gm,gv,gw,gd,gb;
    GlobalTensor<half> x,g,y;
    gm.SetGlobalBuffer((__gm__ float*)Mean);
    gv.SetGlobalBuffer((__gm__ float*)Variance);
    gw.SetGlobalBuffer((__gm__ float*)W);
    gd.SetGlobalBuffer((__gm__ float*)DW);
    gb.SetGlobalBuffer((__gm__ float*)DB);
    x.SetGlobalBuffer((__gm__ half*)X);
    g.SetGlobalBuffer((__gm__ half*)G);
    y.SetGlobalBuffer((__gm__ half*)Out);
    DataCopy(mu,gm,c);DataCopy(std,gv,c);DataCopy(scale,gw,c);
    DataCopy(dw,gd,c);DataCopy(db,gb,c);
    SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
    float inv=1.f/float(int32_t(n*area));
    Adds(std,std,eps,c);
    Sqrt(std,std,c);
    Muls(dw,dw,inv,c);
    Muls(db,db,-inv,c);
    Div(scale,scale,std,c);
    Div(u,mu,std,c);
    Mul(u,u,dw,c);
    Add(u,u,db,c);
    Muls(v,dw,-1.f,c);
    Div(v,v,std,c);
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    UnaryRepeatParams spread(1,1,2,0);
    uint32_t turn=0,prev=~0u;
    BinaryRepeatParams rep(1,1,1,8,8,0);
    for(unsigned i=GetBlockIdx();i<n*c*area/L;i+=GetBlockNum()){
        int id=(turn++)&1;
        auto h=data[2*L*id],k=h[L];
        const unsigned ch=i/(area/400)%(c/16)*16;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(h,x[i*L],L);DataCopy(k,g[i*L],L);
        if(ch!=prev){
            Adds(r,v[ch],0.f,16,4,spread);
            Adds(s,u[ch],0.f,16,4,spread);
            Adds(t,scale[ch],0.f,16,4,spread);
            prev=ch;
        }
        SetFlag<HardEvent::MTE2_V>(id);WaitFlag<HardEvent::MTE2_V>(id);
        Cast(a,h,RoundMode::CAST_NONE,L);
        Cast(b,k,RoundMode::CAST_NONE,L);
        Mul(a,a,r,64,L/64,rep);
        Add(a,b,a,L);
        Add(a,a,s,64,L/64,rep);
        Mul(a,a,t,64,L/64,rep);
        Cast(h,a,RoundMode::CAST_RINT,L);
        SetFlag<HardEvent::V_MTE3>(id);WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(y[i*L],h,L);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void silu_input(void* st,unsigned char* x,unsigned char* g,unsigned char* m,unsigned char* v,
    unsigned char* w,unsigned char* dw,unsigned char* db,unsigned char* dx,unsigned n,unsigned c,unsigned size,float eps){
    if(n>0 && n<=64 && c>0 && c<=512 && c%16==0 && size%400==0 && size>=400)
        bn_silu_dx<<<48,nullptr,st>>>(x,g,m,v,w,dw,db,dx,n,c,size,eps);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(
        _REDUCE,
        "silu_weight",
        [ctypes.c_void_p] * 8 + [ctypes.c_uint32] * 3 + [ctypes.c_float],
    )


@lru_cache(maxsize=1)
def _build_dx():
    return compile_kernel(
        _DX,
        "silu_input",
        [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 3 + [ctypes.c_float],
    )


def _channels(t, x):
    if (
        t is None
        or t.device != x.device
        or t.dtype != torch.float32
        or t.shape != (x.size(1),)
        or not t.is_contiguous()
        or t.storage_offset()
    ):
        return False
    import torch_npu

    return torch_npu.get_storage_size(t) == t.numel() and torch_npu.get_npu_format(
        t
    ) in (0, 2, 3)


def _run(x, y, grad, scale, avg, var, eps):
    n, c, h, w = x.shape
    dx, dy = _empty(x, c), _empty(x, c)
    if not _blocked(dx) or not _blocked(dy):
        return None
    parts = avg.new_empty(2, n * h * w // 400, c)
    with torch.npu.device(x.device):
        _build()(
            active_stream(),
            *[t.data_ptr() for t in (x, y, grad, avg, var, dy, parts)],
            n,
            c,
            h * w,
            eps,
        )
        dw, db = parts.sum(1).unbind()
        _build_dx()(
            active_stream(),
            *[t.data_ptr() for t in (x, dy, avg, var, scale, dw, db, dx)],
            n,
            c,
            h * w,
            eps,
        )
    return dx, dw, db


class _NormSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bias, layer):
        layer.num_batches_tracked.add_(1)
        y, mean, variance = torch.ops.aten.native_batch_norm(
            x,
            scale,
            bias,
            layer.running_mean,
            layer.running_var,
            True,
            layer.momentum,
            layer.eps,
        )
        ctx.save_for_backward(x, y, scale, mean, variance)
        ctx.eps = layer.eps
        # The stock activation may overwrite y. It is private to this unit
        # and needed for the derivative, so keep the pre-activation.
        return F.silu(y)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, y, scale, avg, var = ctx.saved_tensors
        if all(
            t.shape == x.shape and t.device == x.device and _blocked(t)
            for t in (grad, y)
        ) and all(_channels(t, x) for t in (avg, var, scale)):
            result = _run(x, y, grad, scale, avg, var, ctx.eps)
            if result is not None:
                return (*result, None)
        dy = torch.ops.aten.silu_backward(grad, y)
        grads = torch.ops.aten.native_batch_norm_backward(
            dy, x, scale, None, None, avg, var, True, ctx.eps, [True] * 3
        )
        return (*grads, None)


def _forward(unit, x):
    bn = unit.bn
    y = unit.conv(x)
    if (
        _training(unit)
        and bn.training
        and bn.affine
        and bn.track_running_stats
        and bn.momentum is not None
        and bn.eps == 0.001
        and y.ndim == 4
        and len(y) == 32
        and 0 < y.size(1) <= 512
        and y.size(2) == y.size(3)
        and y.size(2) in (20, 40, 80, 160, 320)
        # Include the 32 x 256 x 20 x 20 maps, but keep smaller ones native.
        and y.numel() >= 3_200_000
        and _blocked(y)
        and all(
            _channels(t, y)
            for t in (bn.weight, bn.bias, bn.running_mean, bn.running_var)
        )
        and type(unit.act) is nn.SiLU
        and getattr(unit.act.forward, "__func__", None) is nn.SiLU.forward
        and getattr(bn.forward, "__func__", None) is nn.BatchNorm2d.forward
        and not any(
            t._forward_hooks
            or t._forward_pre_hooks
            or t._backward_hooks
            or t._backward_pre_hooks
            for t in (bn, unit.act)
        )
    ):
        return _NormSiLU.apply(y, bn.weight, bn.bias, bn)
    return unit.act(bn(y))


def optimize_silu(net):
    if _build() is None or _build_dx() is None:
        return
    for m in net.modules():
        if (
            type(m) in (Conv, DWConv)
            and getattr(m.forward, "__func__", None) is Conv.forward
            and type(getattr(m, "bn", None)) is nn.BatchNorm2d
            and type(m.act) is nn.SiLU
        ):
            m.forward = partial(_forward, m)
