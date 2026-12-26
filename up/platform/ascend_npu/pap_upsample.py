"""FP32 gradient of the twofold nearest-neighbor add in PAP's C8 pyramid."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;

namespace { constexpr unsigned K = 2048; }

__global__ __aicore__ void pyr2x2(GM_ADDR Grad, GM_ADDR Output, unsigned jobs, unsigned w) {
    GlobalTensor<float> grad, out;
    grad.SetGlobalBuffer((__gm__ float*)Grad);
    out.SetGlobalBuffer((__gm__ float*)Output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 10*K*sizeof(float));
    auto mem=buf.Get<float>();
    // Read even and odd rows into separate tiles. Each pixel is one 32-byte block.
    DataCopyParams load{uint16_t(2*K/(8*w)), uint16_t(w), uint16_t(w), 0};
    BinaryRepeatParams pairs(1,2,2,8,16,16), next(1,1,2,8,8,16);
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned turn=0;
    for(unsigned t=GetBlockIdx();t<jobs;t+=GetBlockNum()){
        int id=turn++%2;
        auto a=mem[id*5*K],b=a[2*K],v=b[2*K];
        const unsigned base=t*4*K;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(a,grad[base],load);
        DataCopy(b,grad[base+w*8],load);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        // Use the same left-to-right order as the broadcast gradient.
        Add(v,a,a[8],64,K/64,pairs);
        PipeBarrier<PIPE_V>();
        Add(v,v,b,64,K/64,next);
        PipeBarrier<PIPE_V>();
        Add(v,v,b[8],64,K/64,next);
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(out[t*K],v,K);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}

extern "C" void pyrgrad(void* stream,unsigned char* grad,unsigned char* out,unsigned w){
    if(w!=32 && w!=64 && w!=128)return;
    unsigned jobs=(16*32*8*w*w)/(4*K);
    pyr2x2<<<48,nullptr,stream>>>(grad,out,jobs,w);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(_SOURCE, "pyrgrad", [ctypes.c_void_p] * 3 + [ctypes.c_uint32])


def _add(x, upper):
    n, c, h, w, r = upper.shape
    return (x.view(n, c, h, 2, w, 2, r) + upper.view(n, c, h, 1, w, 1, r)).reshape_as(x)


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, upper):
        return _add(x, upper)

    @staticmethod
    def backward(ctx, grad):
        n, c, h, w, k = grad.shape
        import torch_npu

        if torch.is_grad_enabled() or torch_npu.get_npu_format(grad) not in (0, 2):
            return grad, grad.reshape(n, c, h // 2, 2, w // 2, 2, k).sum((3, 5))
        with torch.npu.device(grad.device):
            src = grad.contiguous()
            out = grad.new_empty((n, c, h // 2, w // 2, k))
            _build()(active_stream(), src.data_ptr(), out.data_ptr(), w)
        return grad, out


def upsample_add(x, upper):
    """Nearest-neighbor add with an aligned 2x2 gradient on the training grids."""
    w = x.shape[3]
    if (
        x.device.type == "npu"
        and x.device == upper.device
        and x.dtype == upper.dtype == torch.float32
        and w in (32, 64, 128)
        and x.shape == (16, 32, w, w, 8)
        and upper.shape == (16, 32, w // 2, w // 2, 8)
        and upper.requires_grad
        and torch.is_grad_enabled()
        and _build() is not None
    ):
        return _Add.apply(x, upper)
    return _add(x, upper)
