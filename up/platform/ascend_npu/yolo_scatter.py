"""Write YOLO26 confidence and overlap pairs from one sorted mask on 910B2C."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SCATTER = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E> __aicore__ inline void fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}

__global__ __aicore__ void scatter_pair(GM_ADDR ii,GM_ADDR aa,GM_ADDR bb,GM_ADDR dx,GM_ADDR dy,uint32_t count,uint32_t total){
    // Every core owns disjoint, sorted runs of candidates.
    constexpr uint32_t S=512,W=8192;
    GlobalTensor<uint32_t> index;
    index.SetGlobalBuffer((__gm__ uint32_t*)ii);
    GlobalTensor<float> a,b,x,y;
    a.SetGlobalBuffer((__gm__ float*)aa);
    b.SetGlobalBuffer((__gm__ float*)bb);
    x.SetGlobalBuffer((__gm__ float*)dx);
    y.SetGlobalBuffer((__gm__ float*)dy);
    TPipe p;
    TBuf<TPosition::VECCALC> mem;
    p.InitBuffer(mem,(W*2+S*3)*4);
    auto ar=mem.Get<float>();
    auto br=ar[S],d=br[S],e=d[W];
    auto ids=e[W].ReinterpretCast<uint32_t>();
    DataCopyPadExtParams<float> z{false,0,0,0.f};
    DataCopyPadExtParams<uint32_t> zi{false,0,0,0U};
    for(uint32_t pos=GetBlockIdx()*S;pos<count;pos+=GetBlockNum()*S){
        uint32_t n=(count-pos<S)?(count-pos):S;
        DataCopyExtParams take{1,n*4,0,0,0};
        DataCopyPad(ids,index[pos],take,zi);
        DataCopyPad(ar,a[pos],take,z);
        DataCopyPad(br,b[pos],take,z);
        fence<HardEvent::MTE2_S>();
        uint32_t j=0;
        while(j<n){
            uint32_t base=ids.GetValue(j);
            if(base>=total)return;
            Duplicate(d,0.f,W*2);
            fence<HardEvent::V_S>();
            uint32_t last=0;
            do{
                uint32_t k=ids.GetValue(j)-base;
                if(k>=W)break;
                d.SetValue(k,ar.GetValue(j));
                e.SetValue(k,br.GetValue(j));
                last=k;
                j++;
            }while(j<n);
            if(last>=total-base)return;
            fence<HardEvent::S_MTE3>();
            DataCopyExtParams out{1,(last+1)*4,0,0,0};
            DataCopyPad(x[base],d,out);
            DataCopyPad(y[base],e,out);
            fence<HardEvent::MTE3_V>();
        }
        fence<HardEvent::S_MTE2>();
    }
}
extern "C" void dual(void*st,unsigned char*i,unsigned char*a,unsigned char*b,unsigned char*x,unsigned char*y,unsigned n,unsigned total){
    if(n==0||!total)return;
    scatter_pair<<<48,nullptr,st>>>(i,a,b,x,y,n,total);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(
        _SCATTER, "dual", [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 2
    )


def write_pairs(indices, iou, metric, overlaps, alignment):
    """Indices come from nonzero on a flat mask and are strictly increasing."""
    count = indices.numel()
    total = overlaps.numel()
    if not count:
        return True
    if (
        torch.are_deterministic_algorithms_enabled()
        or indices.device.type != "npu"
        or indices.dtype != torch.int64
        or not 0 < count <= total < 2**31
        or count != iou.numel()
        or count != metric.numel()
        or alignment.numel() != total
        or any(
            v.device != indices.device
            or v.dtype != torch.float32
            or v.requires_grad
            or not v.is_contiguous()
            or not _plain_grid(v)
            for v in (iou, metric, overlaps, alignment)
        )
        or torch.npu.get_device_name(indices.device) != "Ascend910B2C"
        or _build() is None
    ):
        return False
    with torch.npu.device(indices.device):
        offsets = indices.to(torch.int32).contiguous()
        if not _plain_grid(offsets):
            return False
        _build()(
            active_stream(),
            offsets.data_ptr(),
            iou.data_ptr(),
            metric.data_ptr(),
            overlaps.data_ptr(),
            alignment.data_ptr(),
            count,
            total,
        )
    return True
