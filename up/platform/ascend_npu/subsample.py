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


def _launch(src, dst, h, w, backward, kernel=_kernel):
    with torch.npu.device(src.device):
        kernel()(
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


_PACKED = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t tile=8192;
template<bool Back>
__global__ __aicore__ void even_c8(GM_ADDR src, GM_ADDR dst, uint32_t h, uint32_t w,
                                  uint32_t rows, uint32_t groups) {
    const uint32_t oh=(h+1)/2, ow=(w+1)/2;
    const uint32_t sections=(oh+rows-1)/rows;
    GlobalTensor<float> x,y;
    x.SetGlobalBuffer((__gm__ float*)src);
    y.SetGlobalBuffer((__gm__ float*)dst);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,2*tile*4);
    auto buf=storage.Get<float>();
    // Each C8 pixel is one DMA block. Only even pixels are written.
    if constexpr(Back) {
        Duplicate(buf,0.f,2*tile);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
    }
    for (int i=0;i<2;i++) SetFlag<HardEvent::MTE3_MTE2>(i);
    int turn=0;
    for(uint32_t task=GetBlockIdx();task<groups*sections;task+=GetBlockNum()){
        uint32_t channel=task/sections;
        uint32_t first=task%sections*rows;
        uint32_t take=min(rows,oh-first);
        uint32_t dense=(channel*h+2*first)*w*8;
        uint32_t small=(channel*oh+first)*ow*8;
        int id=turn++%2;
        auto local=buf[id*tile];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        for (uint32_t i=0; i<take; i++) {
            if constexpr(Back) {
                DataCopyParams cp{static_cast<uint16_t>(ow),1,0,1};
                DataCopy(local[i*2*w*8],x[small+i*ow*8],cp);
            } else {
                DataCopyParams cp{static_cast<uint16_t>(ow),1,1,0};
                DataCopy(local[i*ow*8],x[dense+i*2*w*8],cp);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(id);
        WaitFlag<HardEvent::MTE2_MTE3>(id);
        if constexpr(Back) {
            DataCopy(y[dense],local,min(2*take,h-2*first)*w*8);
        } else {
            DataCopy(y[small],local,take*ow*8);
        }
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for (int i=0;i<2;i++) WaitFlag<HardEvent::MTE3_MTE2>(i);
}
}
extern "C" void grid8(void* stream, unsigned char* src, unsigned char* dst,
                       uint32_t groups,uint32_t h,uint32_t w,uint32_t back) {
    uint32_t rows=tile/(back?2*w*8:((w+1)/2)*8);
    if(back)even_c8<true><<<48,nullptr,stream>>>(src,dst,h,w,rows,groups);
    else even_c8<false><<<48,nullptr,stream>>>(src,dst,h,w,rows,groups);
}
"""


@lru_cache(maxsize=1)
def _packed_kernel():
    return compile_kernel(
        _PACKED, "grid8", [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 4
    )


def _plain_grid(x):
    import torch_npu

    # A contiguous five-dimensional feature can carry the native NCDHW tag.
    # Its final eight lanes are explicit dimensions, not storage padding.
    return (
        torch_npu.get_npu_format(x) in (0, 2, 30)  # NCHW, ND, NCDHW
        and not x.storage_offset()
        and hasattr(torch_npu, "get_storage_size")
        and torch_npu.get_storage_size(x) == x.numel()
    )


class _EvenPixels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        n, groups, h, w, lanes = x.shape
        ctx.hw = h, w
        y = x.new_empty((n, groups, (h + 1) // 2, (w + 1) // 2, lanes))
        return _launch(x, y, h, w, False, _packed_kernel)

    @staticmethod
    def backward(ctx, grad):
        h, w = ctx.hw
        grad = grad.contiguous()
        if torch.is_grad_enabled() or not _plain_grid(grad):
            # Preserve the differentiable slicing adjoint for higher-order gradients.
            zero = torch.zeros_like(grad)
            full = torch.stack((grad, zero), dim=4).flatten(3, 4)
            full = torch.stack((full, torch.zeros_like(full)), dim=3).flatten(2, 3)
            return full[:, :, :h, :w]
        dx = grad.new_empty((grad.size(0), grad.size(1), h, w, 8))
        return _launch(grad, dx, h, w, True, _packed_kernel)


def subsample_packed(x):
    """Read the stride-two grid of an FP32 projection in NC1HWC0 order."""
    if (
        x.device.type == "npu"
        and x.dtype == torch.float32
        and x.ndim == 5
        and x.size(-1) == 8
        and x.is_contiguous()
        and 0 < x.numel() < 2**31
        and max(x.shape[2:4]) <= 512
        and torch.npu.get_device_name(x.device) == "Ascend910B2C"
    ):
        if _plain_grid(x) and _packed_kernel() is not None:
            return _EvenPixels.apply(x)
    return x[:, :, ::2, ::2].contiguous()
