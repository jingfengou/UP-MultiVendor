"""Check four candidate-box sides in FP32 in a single read of the anchor grid."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SRC = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E> __aicore__ inline void fence(){
    SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);
}
}
__global__ __aicore__ void anchor_mask(GM_ADDR grid,GM_ADDR xy,GM_ADDR output,uint32_t rows,float eps){
    // Round only local compare masks up to a multiple of 256 lanes.
    constexpr uint32_t W=8400,P=8448;
    GlobalTensor<float> g,boxes,result;
    g.SetGlobalBuffer((__gm__ float*)grid);
    boxes.SetGlobalBuffer((__gm__ float*)xy);
    result.SetGlobalBuffer((__gm__ float*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,5*P*4+P/4+128);
    auto x=buf.Get<float>(),y=x[P],t=y[P],a=t[P],ones=a[P];
    auto keep=ones[P].ReinterpretCast<uint8_t>();
    auto tmp=keep[P/8];
    auto coords=tmp[P/8].ReinterpretCast<float>();
    Duplicate(x[W],0.f,P-W); Duplicate(y[W],0.f,P-W);
    Duplicate(ones,1.f,P);
    fence<HardEvent::V_MTE2>();
    DataCopy(x,g[0],W);
    DataCopy(y,g[W],W);
    fence<HardEvent::MTE2_V>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()){
        DataCopyExtParams io{1,16,0,0,0};
        DataCopyPadExtParams<float> pad{false,0,0,0.f};
        DataCopyPad(coords,boxes[4*row],io,pad);
        fence<HardEvent::MTE2_S>();
        float lx=coords.GetValue(0),ly=coords.GetValue(1);
        float rx=coords.GetValue(2),ry=coords.GetValue(3);
        fence<HardEvent::S_MTE2>();
        Adds(t,x,-lx,P);
        CompareScalar(keep,t,eps,CMPMODE::GT,P);
        Adds(t,y,-ly,P);
        CompareScalar(tmp,t,eps,CMPMODE::GT,P);
        And(keep.ReinterpretCast<uint16_t>(),keep.ReinterpretCast<uint16_t>(),tmp.ReinterpretCast<uint16_t>(),P/16);
        Muls(t,x,-1.f,P);
        Adds(t,t,rx,P);
        CompareScalar(tmp,t,eps,CMPMODE::GT,P);
        And(keep.ReinterpretCast<uint16_t>(),keep.ReinterpretCast<uint16_t>(),tmp.ReinterpretCast<uint16_t>(),P/16);
        Muls(t,y,-1.f,P);
        Adds(t,t,ry,P);
        CompareScalar(tmp,t,eps,CMPMODE::GT,P);
        And(keep.ReinterpretCast<uint16_t>(),keep.ReinterpretCast<uint16_t>(),tmp.ReinterpretCast<uint16_t>(),P/16);
        fence<HardEvent::MTE3_V>();
        Select(a,keep,ones,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,P);
        fence<HardEvent::V_MTE3>();
        DataCopy(result[row*W],a,W);
    }
    fence<HardEvent::MTE3_V>();
}
extern "C" void eligibility(void* st,unsigned char* a,unsigned char* x,unsigned char* o,uint32_t rows,float eps){
    if(rows && rows<=48u*256u)anchor_mask<<<48,nullptr,st>>>(a,x,o,rows,eps);
}
"""


@lru_cache(maxsize=1)
def build():
    return compile_kernel(
        _SRC, "eligibility", [ctypes.c_void_p] * 4 + [ctypes.c_uint32, ctypes.c_float]
    )


def inside_grid(anchors, expanded, eps):
    """Use the shared FP32 grid only for the validated detection layout."""
    if (
        anchors.shape != (8400, 2)
        or anchors.device.type != "npu"
        or anchors.device != expanded.device
        or anchors.dtype not in (torch.float32, torch.float16)
        or expanded.dtype != torch.float32
        or expanded.ndim != 3
        or expanded.size(-1) != 4
        or not 0 < expanded.size(0) <= 48
        or not 0 < expanded.size(1) <= 256
        or torch.npu.get_device_name(anchors.device) != "Ascend910B2C"
        or torch.are_deterministic_algorithms_enabled()
        or build() is None
    ):
        return None
    with torch.npu.device(anchors.device):
        coords = expanded.contiguous()
        grid = anchors.T.contiguous().float()
        output = expanded.new_empty((*expanded.shape[:2], 8400))
        if not all(_plain_grid(q) for q in (grid, coords, output)):
            return None
        build()(
            active_stream(),
            grid.data_ptr(),
            coords.data_ptr(),
            output.data_ptr(),
            coords.numel() // 4,
            eps,
        )
    return output
