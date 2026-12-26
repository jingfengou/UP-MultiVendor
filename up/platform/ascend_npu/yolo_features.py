"""YOLO26s input normalization and spatial pyramid pooling in eight-channel layout."""

import ctypes
from functools import lru_cache

import torch
from torch.nn import functional as F

from .compiler import active_stream, compile_kernel

_RGB = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E> __aicore__ inline void fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}
__global__ __aicore__ void expand_rgb(GM_ADDR rgb, GM_ADDR indices, GM_ADDR dest, uint32_t pixels) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t M = 1024;
    pipe.InitBuffer(buf, M * 128);
    auto y = buf.Get<float>();
    auto t = y[M*8];
    auto idx = t[M*4].ReinterpretCast<uint32_t>();
    auto src = y[M*20].ReinterpretCast<uint8_t>();
    auto middle = y[M*21].ReinterpretCast<half>();
    auto denom = y[M*24];
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint32_t> lut;
    GlobalTensor<float> out;
    input.SetGlobalBuffer((__gm__ uint8_t*)rgb);
    lut.SetGlobalBuffer((__gm__ uint32_t*)indices);
    out.SetGlobalBuffer((__gm__ float*)dest);
    DataCopy(idx,lut,M*8);
    Duplicate(t[M*3],0.f,64);
    Duplicate(denom,255.f,3*M);
    for(unsigned i=GetBlockIdx()*M;i<pixels;i+=GetBlockNum()*M) {
        DataCopy(src,input[i*3],M*3);
        fence<HardEvent::MTE2_V>();
        Cast(middle,src,RoundMode::CAST_NONE,M*3);
        PipeBarrier<PIPE_V>();
        Cast(t,middle,RoundMode::CAST_NONE,M*3);
        PipeBarrier<PIPE_V>();
        Div(t,t,denom,M*3);
        PipeBarrier<PIPE_V>();
        Gather(y,t,idx,0,M*8);
        fence<HardEvent::V_MTE3>();
        DataCopy(out[i*8],y,M*8);
        fence<HardEvent::MTE3_V>();
        fence<HardEvent::V_MTE2>();
    }
}
extern "C" void rgb(void *stream, unsigned char*input,unsigned char*lut,unsigned char*dst,unsigned pixels) {
    expand_rgb<<<48,nullptr,stream>>>(input,lut,dst,pixels);
}
"""

_PYRAMID = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E>
__aicore__ inline void fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}
__global__ __aicore__ void pyramid20(GM_ADDR X,GM_ADDR Y,unsigned groups){
    TPipe p;
    TBuf<TPosition::VECCALC> ub;
    constexpr int border=2*32*8, stride=32*32*8, ws=stride+2*border;
    constexpr int start=border+(6*32+6)*8;
    p.InitBuffer(ub,ws*3*4);
    auto a=ub.Get<float>(),h=a[ws],v=h[ws];
    GlobalTensor<float> x,y;
    x.SetGlobalBuffer((__gm__ float*)X);
    y.SetGlobalBuffer((__gm__ float*)Y);
    DataCopyParams read{20,20,0,12},write{20,20,12,0};
    for(unsigned job=GetBlockIdx();job<groups;job+=GetBlockNum()){
        unsigned base=(job/32*128+job%32)*3200;
        Duplicate(a.ReinterpretCast<uint32_t>(),uint32_t(0xff800000),ws);
        fence<HardEvent::V_MTE2>();
        DataCopy(a[start],x[job*3200],read);
        fence<HardEvent::MTE2_MTE3>();
        fence<HardEvent::MTE2_V>();
        DataCopy(y[base],a[start],write);
        for(int i=1;i<4;i++){
            auto src=i==1?a:v;
            Max(h[border],src[border-16],src[border-8],stride);
            Max(h[border],h[border],src[border],stride);
            Max(h[border],h[border],src[border+8],stride);
            Max(h[border],h[border],src[border+16],stride);
            fence<HardEvent::MTE3_V>();
            Max(v[border],h[border-2*256],h[border-256],stride);
            Max(v[border],v[border],h[border],stride);
            Max(v[border],v[border],h[border+256],stride);
            Max(v[border],v[border],h[border+2*256],stride);
            fence<HardEvent::V_MTE3>();
            DataCopy(y[base+32*i*3200],v[start],write);
        }
        fence<HardEvent::MTE3_V>();
    }
}
extern "C" void spp(void*stream,unsigned char*x,unsigned char*y,unsigned groups){
    pyramid20<<<48,nullptr,stream>>>(x,y,groups);
}
"""


@lru_cache(maxsize=1)
def _rgb():
    return compile_kernel(_RGB, "rgb", [ctypes.c_void_p] * 4 + [ctypes.c_uint32])


@lru_cache(maxsize=1)
def _pool():
    return compile_kernel(_PYRAMID, "spp", [ctypes.c_void_p] * 3 + [ctypes.c_uint32])


def make_table(device):
    if _rgb() is None or _pool() is None:
        raise ValueError("AscendC image kernels unavailable")
    # Each row has three source byte offsets and five references to the zero lane.
    indices = torch.arange(1024 * 3, dtype=torch.int32).view(-1, 3)
    return F.pad(indices, (0, 5), value=3 * 1024).flatten().mul_(4).to(device)


def normalize(x, table):
    if (
        x.dtype != torch.uint8
        or x.shape != (8, 640, 640, 3)
        or not x.is_contiguous()
        or x.device.type != "npu"
        or table.device != x.device
    ):
        raise ValueError("Expected eight interleaved RGB images")
    result = x.new_empty((8, 1, 640, 640, 8), dtype=torch.float32)
    _rgb()(
        active_stream(),
        x.data_ptr(),
        table.data_ptr(),
        result.data_ptr(),
        x.numel() // 3,
    )
    return result


def pyramid(x):
    # All three successive 5x5 windows fit within a six-pixel halo.
    # Compose horizontal and vertical maxima in local memory and write each level once.
    if (
        x.shape != (8, 32, 20, 20, 8)
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or x.device.type != "npu"
    ):
        raise ValueError("Unexpected spatial pyramid features")
    result = x.new_empty((8, 128, 20, 20, 8))
    _pool()(active_stream(), x.data_ptr(), result.data_ptr(), 8 * 32)
    return result
