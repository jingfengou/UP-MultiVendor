"""HF32 bottleneck convolutions for DETR training on 910B2C."""

import ctypes
from functools import lru_cache

import torch

from . import packed_conv, subsample
from .compiler import active_stream, compile_kernel

_GRAD = r"""
#include "kernel_operator.h"
using namespace AscendC;
template<int M,int N,int K>
__global__ __aicore__ void one_dw(GM_ADDR X,GM_ADDR G,GM_ADDR Y,
        unsigned batch,unsigned c,unsigned area,unsigned o,unsigned parts){
 if ASCEND_IS_AIV {return;}
 TPipe p;
 TQue<TPosition::A1,1> a1;
 TQue<TPosition::B1,1> b1;
 TQue<TPosition::A2,1> a2;
 TQue<TPosition::B2,1> b2;
 TQue<TPosition::CO1,1> c0;
 p.InitBuffer(a1,2,M*K*4);
 p.InitBuffer(b1,2,N*K*4);
 p.InitBuffer(a2,2,M*K*4);
 p.InitBuffer(b2,2,N*K*4);
 p.InitBuffer(c0,2,M*N*4);
 GlobalTensor<float> x,g,y;
 x.SetGlobalBuffer((__gm__ float*)X);g.SetGlobalBuffer((__gm__ float*)G);y.SetGlobalBuffer((__gm__ float*)Y);
 unsigned ct=c/N,ot=o/M,steps=(area+K-1)/K;
 SetHF32Mode(true);SetHF32TransMode(false);
 for(unsigned t=GetBlockIdx();t<ct*ot*parts;t+=GetBlockNum()){
     unsigned row=(t/ct)%ot*M,col=t%ct*N,id=t/(ct*ot);
     unsigned lo=(id*(steps*batch))/parts,hi=((id+1)*(steps*batch))/parts;
     auto out=c0.AllocTensor<float>();
     for(unsigned it=lo;it<hi;++it){
         unsigned item=it/steps,first=it%steps*K;
         unsigned valid=area-first<K?area-first:K;
         auto ra=a1.AllocTensor<float>(),rb=b1.AllocTensor<float>();
         if(valid<K){
             InitConstValue(ra,InitConstValueParams<float>(1,M*K/8,0,0.0f));
             InitConstValue(rb,InitConstValueParams<float>(1,N*K/8,0,0.0f));
             PipeBarrier<PIPE_MTE2>();
         }
         for(unsigned k=0;k<valid;k+=16){
             unsigned z=(valid-k<16?valid-k:16);
             DataCopyParams ca{M/8,(uint16_t)z,(uint16_t)(area-z),(uint16_t)(16-z)};
             DataCopyParams cb{N/8,(uint16_t)z,(uint16_t)(area-z),(uint16_t)(16-z)};
             DataCopy(ra[k*M],g[(item*o+row)*area+(first+k)*8],ca);
             DataCopy(rb[k*N],x[(item*c+col)*area+(first+k)*8],cb);
         }
         a1.EnQue(ra);b1.EnQue(rb);
         auto aa=a1.DeQue<float>(),bb=b1.DeQue<float>();
         auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();
         // Each pair of 16x8 tiles forms one 16x16 transpose in L0.
         unsigned count=K/16;
         LoadData2dTransposeParams ta(0,count,M/16,1,0),tb(0,N/16,1,0,N/16-1);
         for(int m=0;m<M/16;++m)LoadDataWithTranspose(au[m*K*16],aa[m*256],ta);
         for(int k=0;k<count;++k)LoadDataWithTranspose(bu[k*N*16],bb[k*N*16],tb);
         a2.EnQue(au);b2.EnQue(bu);
         a1.FreeTensor(aa);b1.FreeTensor(bb);
         auto a=a2.DeQue<float>(),b=b2.DeQue<float>();
         MmadParams mm;
         mm.m=M;mm.n=N;mm.k=K;mm.cmatrixInitVal=(it==lo);
         Mmad(out,a,b,mm);
         a2.FreeTensor(a);b2.FreeTensor(b);
     }
     c0.EnQue(out);auto ans=c0.DeQue<float>();
     FixpipeParamsV220 fix(N,M,M,c,false);
     Fixpipe<float,float>(y[(id*o+row)*c+col],ans,fix);
     c0.FreeTensor(ans);
 }
 SetHF32Mode(false);
}

extern "C" void projection_grad(void* stream,unsigned char* x,unsigned char* g,unsigned char* y,
        unsigned batch,unsigned c,unsigned area,unsigned o,unsigned parts,unsigned m,unsigned n){
 #define GO(a,b) one_dw<a,b,64><<<24,nullptr,stream>>>(x,g,y,batch,c,area,o,parts)
 if(m==64){GO(64,64);}
 else if(n==128){GO(128,128);}
 else {GO(128,64);}
 #undef GO
}

"""


@lru_cache(maxsize=1)
def build_gradient():
    return compile_kernel(
        _GRAD, "projection_grad", [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 7
    )


def weight_gradient(x, grad):
    """Multiply grad.T by x over batch and spatial positions in 64-pixel tiles."""
    batch, groups, h, w, _ = x.shape
    c, o = groups * 8, grad.size(1) * 8
    m = 128 if o >= 128 else 64
    n = 128 if min(c, o) >= 128 else 64
    tiles = (o // m) * (c // n)
    pieces = min(batch * ((h * w + 63) // 64), max(1, 48 // tiles))
    result = x.new_empty((pieces, o, c))
    build_gradient()(
        active_stream(),
        x.data_ptr(),
        grad.data_ptr(),
        result.data_ptr(),
        batch,
        c,
        h * w,
        o,
        pieces,
        m,
        n,
    )
    return result[0] if pieces == 1 else result.sum(0)


def _downsample_dx(grad, transposed, h, w):
    """Apply the adjoint of the stride-two grid, then the HF32 filter."""
    n, groups, _, _, lanes = grad.shape
    channels = groups * lanes
    dense = grad.new_empty((n, groups, h, w, lanes))
    subsample._launch(grad, dense, h, w, True, subsample._packed_kernel)
    return packed_conv._conv(
        dense, transposed, None, (channels, channels, 3, 1, 1), hf32=True
    )


class Projection(torch.autograd.Function):
    """C8 projections and spatial convolutions with the original gradient precision."""

    @staticmethod
    def forward(ctx, x, weight, filters=None, stride=1):
        o, c, k, r = weight.shape
        if (
            stride not in (1, 2)
            or (stride == 2 and (k != 3 or c not in (128, 512)))
            or k not in (1, 3)
            or r != k
            or (k == 3 and (c != o or c > 512))
            or c not in (64, 128, 256, 512, 1024, 2048)
            or o not in (64, 128, 256, 512, 1024, 2048)
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or not x.is_contiguous()
            or weight.device != x.device
        ):
            raise ValueError("Expected a contiguous FP32 bottleneck filter")
        transposed = None
        if filters is not None:
            blocked, transposed = filters[weight]
            stream = torch.npu.current_stream(weight.device)
            blocked.record_stream(stream)
            if transposed is not None:
                transposed.record_stream(stream)
        else:
            blocked = packed_conv.training_filter(weight)
        ctx.stride = stride
        ctx.save_for_backward(x, weight, blocked, transposed)
        return packed_conv._conv(x, blocked, None, (c, o, k, stride, k // 2), hf32=True)

    @staticmethod
    def backward(ctx, grad):
        x, weight, blocked, transposed = ctx.saved_tensors
        batch, _, h, w, _ = x.shape
        o, c, k, _ = weight.shape
        dx = dw = None
        with torch.npu.device(x.device):
            grad = grad.contiguous()
            if ctx.stride == 2 and (
                transposed is None
                or max(h, w) > 512
                or not subsample._plain_grid(grad)
                or subsample._packed_kernel() is None
            ):
                # Fall back to CANN when the grid kernel is unavailable.
                dx, dw, _ = torch.ops.aten.convolution_backward.default(
                    packed_conv.unpack(grad),
                    packed_conv.unpack(x),
                    weight,
                    None,
                    [2, 2],
                    [1, 1],
                    [1, 1],
                    False,
                    [0, 0],
                    1,
                    [ctx.needs_input_grad[0], ctx.needs_input_grad[1], False],
                )
                return (
                    packed_conv.pack(dx) if ctx.needs_input_grad[0] else None,
                    dw,
                    None,
                    None,
                )
            if ctx.needs_input_grad[0]:
                if transposed is None:
                    transposed = packed_conv.training_filter(weight, transpose=True)
                if ctx.stride == 2:
                    dx = _downsample_dx(grad, transposed, h, w)
                else:
                    dx = packed_conv._conv(
                        grad, transposed, None, (o, c, k, 1, k // 2), hf32=True
                    )
            if ctx.needs_input_grad[1]:
                if k == 1 and h * w <= 65535:
                    dw = weight_gradient(x, grad).view_as(weight)
                elif k == 3 and c == 512 and ctx.stride == 1:
                    # For stage 4 the packed filter-gradient kernel rounds
                    # differently. Keep the recipe's planar weight gradient.
                    dw = torch.ops.aten.convolution_backward.default(
                        packed_conv.unpack(grad),
                        packed_conv.unpack(x),
                        weight,
                        None,
                        [1, 1],
                        [1, 1],
                        [1, 1],
                        False,
                        [0, 0],
                        1,
                        [False, True, False],
                    )[1]
                else:
                    # The pointwise DMA stride is a 16-bit count of 32-byte blocks.
                    buf = torch.empty_like(blocked)
                    packed_conv._launch(
                        x,
                        blocked,
                        None,
                        grad,
                        (batch, c, h, w, o, k, ctx.stride, k // 2),
                        dw=buf,
                    )
                    dw = packed_conv.restore_filter(buf, weight)
        return (dx, dw, None, None)[: len(ctx.needs_input_grad)]
