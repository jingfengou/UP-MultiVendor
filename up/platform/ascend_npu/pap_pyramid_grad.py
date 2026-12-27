"""Combine the two FP32 gradients of the PAP pyramid before restoring C8."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_CODE = r"""
#include "kernel_operator.h"
using namespace AscendC;
template<unsigned Rows>
__global__ __aicore__ void pap_fpn_grad(GM_ADDR image,GM_ADDR head,GM_ADDR out,GM_ADDR table,unsigned area){
    constexpr unsigned K=Rows*256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    pipe.InitBuffer(memory,K*7*4);
    auto idx=memory.Get<uint32_t>();
    auto buf=idx[K].ReinterpretCast<float>();
    GlobalTensor<uint32_t> order;
    order.SetGlobalBuffer((__gm__ uint32_t*)table);
    DataCopy(idx,order,K);
    GlobalTensor<float> a,b,y;
    a.SetGlobalBuffer((__gm__ float*)image);
    b.SetGlobalBuffer((__gm__ float*)head);
    y.SetGlobalBuffer((__gm__ float*)out);
    DataCopyParams gather{32,Rows,uint16_t(area-Rows),0};
    DataCopyParams scatter{32,Rows,0,uint16_t(area-Rows)};
    for(int i=0;i<2;++i) SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned toggle=0;
    for(unsigned tile=GetBlockIdx();tile<16*area/Rows;tile+=GetBlockNum()){
        uint32_t slot=(toggle++)&1;
        auto x=buf[slot*3*K],z=x[K],w=x[2*K];
        unsigned pixel=tile*Rows,n=pixel/area;
        unsigned offset=n*area*256+(pixel%area)*8;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(x,a[tile*K],K);
        DataCopy(z,b[offset],gather);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        Gather(w,x,idx,0,K);
        Add(w,w,z,K);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(y[offset],w,scatter);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    for(int i=0;i<2;++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void grad_fpn(void* st,unsigned char* a,unsigned char* b,unsigned char* out,unsigned char* idx,unsigned area){
    if (area!=4096 && area!=16384) return;
    pap_fpn_grad<16><<<48,nullptr,st>>>(a,b,out,idx,area);
}
"""


@lru_cache(maxsize=1)
def build_merge():
    return compile_kernel(_CODE, "grad_fpn", [ctypes.c_void_p] * 5 + [ctypes.c_uint32])


@lru_cache(maxsize=8)
def _table(device):
    return (
        torch.arange(16 * 256, dtype=torch.int32)
        .mul_(4)
        .view(16, 32, 8)
        .transpose(0, 1)
        .contiguous()
        .flatten()
        .to(device)
    )


def _merge(roi, head):
    import torch_npu

    r = roi.permute(0, 2, 3, 1)
    n, g, h, w, d = head.shape
    # A 16-pixel tile contains 32 eight-channel groups. Only the two
    # largest regular grids benefit from this extra scheduling step.
    if (
        head.is_contiguous()
        and r.is_contiguous()
        and head.dtype == torch.float32
        and r.dtype == head.dtype
        and head.device == r.device
        and n == 16
        and g == 32
        and h == w
        and h in (64, 128)
        and d == 8
        and r.shape == (16, h, w, 256)
        and all(torch_npu.get_npu_format(x) in (0, 2, 30) for x in (r, head))
    ):
        y = torch.empty_like(head)
        with torch.npu.device(y.device):
            build_merge()(
                active_stream(),
                r.data_ptr(),
                head.data_ptr(),
                y.data_ptr(),
                _table(y.device).data_ptr(),
                h * w,
            )
        return y
    return head + r.reshape(n, h, w, g, d).permute(0, 3, 1, 2, 4)


class _Dual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        ctx.set_materialize_grads(False)
        n, c, h, w, r = t.shape
        y = t.permute(0, 2, 3, 1, 4).reshape(n, h, w, c * r).permute(0, 3, 1, 2)
        return t, y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, head, roi):
        if roi is None:
            return head
        if head is None:
            n, c, h, w = roi.shape
            return (
                roi.permute(0, 2, 3, 1)
                .reshape(n, h, w, 32, 8)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
        return _merge(roi, head)


def split(x):
    return _Dual.apply(x)
