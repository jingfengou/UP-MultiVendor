"""FP32 geometry for already selected YOLO26 label-assignment candidates."""

import ctypes
import math
from functools import lru_cache

import torch

from up.tasks.det.plugins.yolo26.models.loss import complete_iou as reference

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E> __aicore__ inline void fence() { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }
constexpr unsigned L=1024;
}
__global__ __aicore__ void candidate_ciou(GM_ADDR lhs,GM_ADDR rhs,GM_ADDR result,unsigned rows,unsigned width) {
    GlobalTensor<float> a,b,out;
    a.SetGlobalBuffer((__gm__ float*)lhs);
    b.SetGlobalBuffer((__gm__ float*)rhs);
    out.SetGlobalBuffer((__gm__ float*)result);
    TPipe p;
    TBuf<TPosition::VECCALC> local;
    p.InitBuffer(local, L*33*4);
    auto data=local.Get<float>();
    auto x=data[8*L],y=data[12*L],raw=data[16*L];
    auto v=data[20*L],w=data[21*L],t=data[22*L],u=data[23*L];
    auto area=data[24*L],inter=data[25*L],diag=data[26*L],dist=data[27*L];
    auto ids=data[28*L].ReinterpretCast<int32_t>();
    CreateVecIndex(ids,0,L);
    ShiftLeft(ids,ids,static_cast<int32_t>(4),L);
    DataCopyPadExtParams<float> pad{false,0,0,0.f};
    SetFlag<HardEvent::MTE3_V>(0);
    for(unsigned begin=GetBlockIdx()*L;begin<rows;begin+=GetBlockNum()*L){
        unsigned n=(rows-begin<L)?rows-begin:L;
        DataCopyExtParams block{1,n*16,0,0,0};
        DataCopyExtParams row{1,n*4,0,0,0};
        // Short final rows must not divide uninitialized values in unused lanes.
        if(n<L){
            Duplicate(data,0.f,8*L);
            fence<HardEvent::V_MTE2>();
        }
        DataCopyPad(data,a[begin*4],block,pad);
        DataCopyPad(data[4*L],b[begin*4],block,pad);
        fence<HardEvent::MTE2_V>();
        for(int i=0;i<4;i++){
            Gather(x[i*L],data,ids.ReinterpretCast<uint32_t>(),4*i,L);
            Gather(y[i*L],data[4*L],ids.ReinterpretCast<uint32_t>(),4*i,L);
        }
        fence<HardEvent::V_MTE2>();
        WaitFlag<HardEvent::MTE3_V>(0);
        for(int i=0;i<2;i++){
            auto box=i?y:x;
            Sub(v,box[2*L],box,L);
            Sub(w,box[3*L],box[L],L); Adds(w,w,1.e-7f,L);
            Div(raw[(i+2)*L],v,w,L);
            if(i==0) Mul(area,v,w,L);
            else{ Mul(t,v,w,L);Add(area,area,t,L); }
        }
        for(int j=0;j<2*L;j+=L){
            Min(v,x[j+2*L],y[j+2*L],L); Max(w,x[j],y[j],L);
            Sub(t,v,w,L); Maxs(t,t,0.f,L);
            if(j==0) Adds(inter,t,0.f,L); else Mul(inter,inter,t,L);
            Max(v,x[j+2*L],y[j+2*L],L); Min(w,x[j],y[j],L);
            Sub(u,v,w,L); Mul(t,u,u,L);
            if(j==0) Adds(diag,t,0.f,L); else Add(diag,diag,t,L);
            Add(v,y[j],y[j+2*L],L); Sub(w,v,x[j],L);Sub(u,w,x[j+2*L],L);
            Mul(t,u,u,L);
            if(j==0) Adds(dist,t,0.f,L); else Add(dist,dist,t,L);
        }
        Sub(area,area,inter,L);Adds(area,area,1.e-7f,L);
        Div(raw,inter,area,L);
        Adds(diag,diag,1.e-7f,L);Muls(dist,dist,.25f,L);
        Div(raw[L],dist,diag,L);
        fence<HardEvent::V_MTE3>();
        for(int j=0;j<4;j++)DataCopyPad(out[j*width+begin],raw[L*j],row);
        SetFlag<HardEvent::MTE3_V>(0);
    }
    WaitFlag<HardEvent::MTE3_V>(0);
}
extern "C" void prepare_ciou(void* st,unsigned char* a,unsigned char* b,unsigned char* out,unsigned n,unsigned width){
    if(n && width>=n && n<134217728)candidate_ciou<<<48,nullptr,st>>>(a,b,out,n,width);
}
"""


@lru_cache(maxsize=1)
def build():
    return compile_kernel(
        _SOURCE, "prepare_ciou", [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 2
    )


def fused(a, b):
    n = len(a)
    stride = (n + 7) // 8 * 8
    raw = a.new_empty((4, stride))
    with torch.npu.device(a.device):
        build()(active_stream(), a.data_ptr(), b.data_ptr(), raw.data_ptr(), n, stride)
        x = raw[:, :n]
        # Keep CANN's atan kernel and the original aspect-ratio weights.
        ratio = x[2:].atan()
        aspect = (4 / math.pi**2) * (ratio[1] - ratio[0]).pow(2)
        alpha = aspect / (aspect - x[0] + (1 + 1.0e-7))
        return (x[0] - (x[1] + aspect * alpha)).unsqueeze(-1)


def ciou(a, b):
    if (
        a.device.type == "npu"
        and a.device == b.device
        and a.dtype == b.dtype == torch.float32
        and not (a.requires_grad or b.requires_grad)
        and not torch.are_deterministic_algorithms_enabled()
        and a.ndim == 2
        and a.shape == b.shape
        and a.shape[1] == 4
        and 0 < len(a) < 2**27
        and a.is_contiguous()
        and b.is_contiguous()
        and _plain_grid(a)
        and _plain_grid(b)
        and build() is not None
    ):
        return fused(a, b)
    return reference(a, b)
