"""Stride-two 1x1 training inputs, including odd heights and widths."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace { constexpr uint32_t K=4096; }

template<bool Back>
__global__ __aicore__ void asc_even_grid(GM_ADDR In,GM_ADDR Out,uint32_t planes,
                                          uint32_t height,uint32_t width) {
    const uint32_t small=(width+1)/2;
    const uint32_t rows=(height+1)/2;
    const uint32_t pitch=(small+7)/8*8;
    const uint32_t chunk=K/pitch;
    const uint32_t tiles=(rows+chunk-1)/chunk;
    // Row starts in UB are 32-byte aligned. Keep input and output pitches 2:1.
    const uint32_t gap=pitch/4-(width+7)/8;
    GlobalTensor<float> input,output;
    input.SetGlobalBuffer((__gm__ float*)In);
    output.SetGlobalBuffer((__gm__ float*)Out);
    TPipe pipe;
    TBuf<TPosition::VECCALC> index;
    TQue<QuePosition::VECIN,2> from;
    TQue<QuePosition::VECOUT,2> to;
    pipe.InitBuffer(index,K*8);
    pipe.InitBuffer(from,2,(Back?K+8:K*2)*4);
    pipe.InitBuffer(to,2,(Back?K*2:K)*4);
    auto ids=index.Get<int32_t>();
    if constexpr(Back){
        CreateVecIndex(ids,0,2*K);
        ShiftRight(ids,ids,static_cast<int32_t>(1),2*K);
        ShiftLeft(ids,ids,static_cast<int32_t>(2),2*K);
        // Odd columns gather a shared zero just beyond the last input slot.
        uint64_t odds[]={0xaaaaaaaaaaaaaaaaULL,0};
        Duplicate(ids,static_cast<int32_t>(K*4),odds,2*K/64,1,8);
    }else{
        CreateVecIndex(ids,0,K);
        ShiftLeft(ids,ids,static_cast<int32_t>(3),K);
    }
    DataCopyPadExtParams<float> pad{false,0,0,0.0f};
    for(uint32_t i=GetBlockIdx();i<tiles*planes;i+=GetBlockNum()) {
        uint32_t item=i/tiles;
        uint32_t line=(i-item*tiles)*chunk;
        uint16_t n=rows-line<chunk?rows-line:chunk;
        uint32_t start=(item*height+line*2)*width;
        uint32_t other=(item*rows+line)*small;
        auto tmp=from.AllocTensor<float>();
        if constexpr(Back) {
            DataCopyExtParams rd{n,small*4,0,0,0};
            DataCopyPad(tmp,input[other],rd,pad);
        } else {
            DataCopyExtParams rd{n,width*4,width*4,gap,0};
            DataCopyPad(tmp,input[start],rd,pad);
        }
        from.EnQue(tmp);
        auto x=from.DeQue<float>();
        auto y=to.AllocTensor<float>();
        if constexpr(Back) {
            Duplicate(x[K],0.f,8);
            Gather(y,x,ids.ReinterpretCast<uint32_t>(),0,n*pitch*2);
        }else{
            Gather(y,x,ids.ReinterpretCast<uint32_t>(),0,n*pitch);
        }
        to.EnQue(y);
        from.FreeTensor(x);
        auto z=to.DeQue<float>();
        if constexpr(Back){
            DataCopyExtParams wr{n,width*4,gap,width*4,0};
            DataCopyPad(output[start],z,wr);
        } else{
            DataCopyExtParams wr{n,small*4,0,0,0};
            DataCopyPad(output[other],z,wr);
        }
        to.FreeTensor(z);
    }
}
extern "C" void sub2(void* stream, unsigned char* x,unsigned char* y,
                     uint32_t planes,uint32_t h,uint32_t w,int backward){
    if(backward)asc_even_grid<true><<<48,nullptr,stream>>>(x,y,planes,h,w);
    else asc_even_grid<false><<<48,nullptr,stream>>>(x,y,planes,h,w);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(_SOURCE, "sub2", [ctypes.c_void_p] * 3 + [ctypes.c_uint] * 4)


def _launch(src, dst, h, w, backward):
    with torch.npu.device(src.device):
        _kernel()(
            active_stream(),
            src.data_ptr(),
            dst.data_ptr(),
            src.size(0) * src.size(1),
            h,
            w,
            backward,
        )
    return dst


def sample(x):
    h, w = x.shape[-2:]
    if (
        x.device.type != "npu"
        or x.dtype != torch.float32
        or x.ndim != 4
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**31
        or w > 8192
        or torch.npu.get_device_name(x.device) != "Ascend910B2C"
        or _kernel() is None
    ):
        return None
    import torch_npu

    if torch_npu.get_npu_format(x) not in (0, 2):
        return None
    y = x.new_empty((x.size(0), x.size(1), (h + 1) // 2, (w + 1) // 2))
    return _launch(x, y, h, w, 0)


def restore(grad, h, w):
    dx = grad.new_zeros((grad.size(0), grad.size(1), h, w))
    return _launch(grad.contiguous(), dx, h, w, 1)
