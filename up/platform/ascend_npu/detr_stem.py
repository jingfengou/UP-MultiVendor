"""Frozen DETR input stage. The first convolution still uses CANN's own kernel."""

import ctypes
from functools import lru_cache

import torch
from torch import nn

from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t T=8,P=768,A=(2*T+1)*P,B=T*P,C=B/2;
template<HardEvent E>
__aicore__ inline void fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}
// Affine, activation and 3x3 stride-2 pooling of an NCHW frozen stem.
__global__ __aicore__ void frozen_pool(GM_ADDR X,GM_ADDR AB, GM_ADDR LUT, GM_ADDR Y,
    uint32_t n,uint32_t h,uint32_t w){
    GlobalTensor<float> src,dst,coeff;
    GlobalTensor<uint32_t> map;
    src.SetGlobalBuffer((__gm__ float*)X);
    dst.SetGlobalBuffer((__gm__ float*)Y);
    coeff.SetGlobalBuffer((__gm__ float*)AB);
    map.SetGlobalBuffer((__gm__ uint32_t*)LUT);
    const uint32_t oh=(h+1)/2,ow=(w+1)/2;
    const uint32_t pitch=(w+63)/64*64,tiles=(oh+T-1)/T;
    TPipe p;
    TBuf<TPosition::VECCALC> buf;
    p.InitBuffer(buf,4*(A+B+5*C+128));
    auto a=buf.Get<float>(),b=a[A],v=b[B],u=v[C],ab=u[C];
    auto lut=ab[128].ReinterpretCast<uint32_t>();
    DataCopy(ab,coeff,128);
    DataCopy(lut,map,3*T*ow);
    fence<HardEvent::MTE2_S>();
    fence<HardEvent::MTE2_V>();
    uint16_t br=pitch/8;
    BinaryRepeatParams first(1,1,1,br,br*2,br*2);
    BinaryRepeatParams last(1,1,1,br,br,br*2);
    DataCopyPadExtParams<float> pad{true,0,uint8_t((8-w%8)%8),0.f};
    for(uint32_t i=GetBlockIdx();i<n*64*tiles;i+=GetBlockNum()){
        uint32_t c=i/tiles,k=i%tiles*T;
        uint32_t start=k?2*k-1:0;
        uint16_t rows=oh-k<T?oh-k:T;
        uint16_t skip=k==0;
        uint16_t r=2*rows+1-skip;
        r=(start+r>h)?h-start:r;
        auto scale=ab.GetValue(c%64);
        auto offset=ab.GetValue(64+c%64);
        DataCopyExtParams rd{r,w*4,0,(pitch-(w+7)/8*8)/8,0};
        if(rows<T)Duplicate(b[rows*pitch],0.f,(T-rows)*pitch);
        DataCopyPad(a[skip*pitch],src[(c*h+start)*w],rd,pad);
        if(skip)Duplicate(a,0.f,pitch);
        if(r+skip<2*rows+1)Duplicate(a[(r+skip)*pitch],0.f,pitch);
        fence<HardEvent::MTE2_V>();
        auto x=a[skip*pitch];
        Muls(x,x,scale,r*pitch);
        Adds(x,x,offset,r*pitch);
        Relu(x,x,r*pitch);
        PipeBarrier<PIPE_V>();
        for(int j=0;j<pitch;j+=64){
            Max(b[j],a[j],a[j+pitch],64,rows,first);
            Max(b[j],b[j],a[j+2*pitch],64,rows,last);
        }
        PipeBarrier<PIPE_V>();
        uint32_t count=(rows*ow+7)/8*8;
        Gather(v,b,lut,0,count);
        Gather(u,b,lut[T*ow],0,count);
        Max(v,v,u,count);
        PipeBarrier<PIPE_V>();
        Gather(u,b,lut[2*T*ow],0,count);
        Max(v,v,u,count);
        fence<HardEvent::V_MTE3>();
        DataCopyExtParams wr{1,rows*ow*4,0,0,0};
        DataCopyPad(dst[(c*oh+k)*ow],v,wr);
        fence<HardEvent::V_MTE2>();
        fence<HardEvent::MTE3_V>();
    }
}
extern "C" void stem_pool(void* stream,unsigned char* x,unsigned char* ab,unsigned char* lut,unsigned char* y,unsigned n,unsigned h,unsigned w){
    frozen_pool<<<48,nullptr,stream>>>(x,ab,lut,y,n,h,w);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _SOURCE, "stem_pool", [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 3
    )


@lru_cache(maxsize=192)
def _neighbors(width, device):
    # Each output samples the three columns around its even input coordinate.
    # Clamping is equivalent to -inf padding under max pooling.
    pitch = (width + 63) // 64 * 64
    y = torch.arange(8, dtype=torch.int32, device="cpu")[:, None] * pitch
    x = torch.arange(0, width, 2, dtype=torch.int32, device="cpu")[None, :]
    indices = torch.stack([y + (x + i).clamp(0, width - 1) for i in (-1, 0, 1)])
    return (4 * indices).to(device)


def _eligible(body, x):
    pool = body.maxpool
    if (
        x.requires_grad
        or x.dtype != torch.float32
        or x.ndim != 4
        or x.shape[1] != 64
        or not x.is_contiguous()
        or x.storage_offset()
        or not 1 <= len(x) <= 8
        or min(x.shape[2:]) < 32
        or max(x.shape[2:]) > 768
        or type(body.bn1) is not FrozenBatchNorm2d
        or type(body.relu) is not nn.ReLU
        or type(pool) is not nn.MaxPool2d
        or (pool.kernel_size, pool.stride, pool.padding, pool.dilation) != (3, 2, 1, 1)
        or pool.return_indices
        or pool.ceil_mode
        or any(
            m._forward_hooks or m._forward_pre_hooks
            for m in (body.bn1, body.relu, pool)
        )
    ):
        return False
    import torch_npu

    return (
        torch_npu.get_npu_format(x) in (0, 2)
        and torch_npu.get_storage_size(x) == x.numel()
    )


def stem(body, image, coefficients):
    x = body.conv1(image)
    if not _eligible(body, x) or _kernel() is None:
        return body.maxpool(body.relu(body.bn1(x)))
    n, _, h, w = x.shape
    ab = coefficients(body.bn1)
    if (
        ab.shape != (128,)
        or ab.dtype != x.dtype
        or ab.device != x.device
        or not ab.is_contiguous()
        or ab.requires_grad
    ):
        return body.maxpool(body.relu(body.bn1(x)))
    indices = _neighbors(w, x.device)
    y = x.new_empty(n, 64, (h + 1) // 2, (w + 1) // 2)
    _kernel()(
        active_stream(),
        x.data_ptr(),
        ab.data_ptr(),
        indices.data_ptr(),
        y.data_ptr(),
        n,
        h,
        w,
    )
    return y
