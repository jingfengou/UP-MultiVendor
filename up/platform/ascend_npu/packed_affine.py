"""Packed FP32 affine, residual and ReLU with a one-bit activation mask."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace { constexpr unsigned width=6144; }
template<bool Back, bool Residual, bool Active, bool Join=false>
__global__ __aicore__ void frozen_c8(GM_ADDR X,GM_ADDR AB,GM_ADDR R,GM_ADDR Y,GM_ADDR DR,GM_ADDR Other,
        unsigned c,unsigned area,unsigned jobs){
    GlobalTensor<float> x,scale,r,y,dr,additional;
    if constexpr(Join)additional.SetGlobalBuffer((__gm__ float*)Other);
    x.SetGlobalBuffer((__gm__ float*)X);
    scale.SetGlobalBuffer((__gm__ float*)AB);
    r.SetGlobalBuffer((__gm__ float*)R);
    y.SetGlobalBuffer((__gm__ float*)Y);
    dr.SetGlobalBuffer((__gm__ float*)DR);
    // One activation bit per spatial lane, with 32-byte aligned transfers.
    GlobalTensor<uint8_t> mask;
    mask.SetGlobalBuffer((__gm__ uint8_t*)(Back ? R : DR));
    TPipe p;
    TBuf<TPosition::VECCALC> storage;
    p.InitBuffer(storage,(6*width+2*c)*4+(Join?width/4:0));
    auto v=storage.Get<float>();
    auto ab=v[6*width];

    DataCopy(ab,scale,2*c);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    BinaryRepeatParams broad(1,1,0,8,8,0);
    for(int i=0;i<2;i++)SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned tiles=(area*8+width-1)/width;
    unsigned turn=0;
    for(unsigned t=GetBlockIdx();t<jobs;t+=GetBlockNum()){
        int id=turn++%2;
        unsigned group=t/tiles;
        unsigned ch=(group*8)%c;
        unsigned col=(t%tiles)*width;
        unsigned off=group*area*8+col;
        unsigned count=area*8-col;
        if(count>width)count=width;
        unsigned reps=(count+63)/64;
        auto a=v[3*width*id];
        auto b=a[width];
        auto tmp=b[width];
        auto bits=(Back?b:tmp).ReinterpretCast<uint8_t>();
        if constexpr(Join)bits=ab[2*c].ReinterpretCast<uint8_t>()[id*(width/8)];
        uint32_t pad=(count+255)/256*256;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(a,x[off],count);
        if constexpr(Join)DataCopy(b,additional[off],count);
        if constexpr(!Back&&Residual)DataCopy(b,r[off],count);
        if constexpr(Back&&Active)DataCopy(bits,mask[t*(width/8)],pad/8);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        if constexpr(Back&&Active){
            if constexpr(Join)Add(a,a,b,count);
            if(pad>count)Duplicate(a[count],0.f,pad-count);
            Select(tmp,bits,a,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,pad);
            Mul(a,tmp,ab[ch],64,reps,broad);
        }else{
            Mul(a,a,ab[ch],64,reps,broad);
            if constexpr(!Back)Add(a,a,ab[c+ch],64,reps,broad);
            if constexpr(Residual)Add(a,a,b,count);
            if constexpr(Active){
                Relu(a,a,count);
                if(pad>count)Duplicate(a[count],0.f,pad-count);
                CompareScalar(bits,a,0.f,CMPMODE::GT,pad);
            }
        }
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(y[off],a,count);
        if constexpr(Back&&Residual)DataCopy(dr[off],tmp,count);
        if constexpr(!Back&&Active)DataCopy(mask[t*(width/8)],bits,pad/8);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void freeze8(void* st,unsigned char* x,unsigned char* a,unsigned char* r,
         unsigned char* y,unsigned char* dr,unsigned char* other,unsigned n,unsigned c,unsigned h,unsigned mode) {
    unsigned jobs=n*(c/8)*((h*8+width-1)/width);
    unsigned blocks=jobs<48?jobs:48;
#define GO(b,s,f) frozen_c8<b,s,f><<<blocks,nullptr,st>>>(x,a,r,y,dr,other,c,h,jobs)
    switch(mode){
        case 0:GO(false,false,true);break;
        case 1:GO(false,true,true);break;
        case 2:GO(true,false,true);break;
        case 3:
            if(other)frozen_c8<true,true,true,true><<<blocks,nullptr,st>>>(x,a,r,y,dr,other,c,h,jobs);
            else {GO(true,true,true);}
            break;
        case 4:GO(false,false,false);break;
        case 5:GO(true,false,false);break;
    }
}

"""


@lru_cache(maxsize=1)
def build_affine():
    return compile_kernel(
        _SOURCE, "freeze8", [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 4
    )


def affine(x, coeff, extra, mode, second=None):
    n, groups, h, w, lanes = x.shape
    # Each 6144-element tile writes at most 768 bytes. The final tile
    # consumes only the aligned prefix, including when the width is odd.
    mask_shape = (n * groups * ((h * w + 767) // 768), 768)
    backward = mode in (2, 3)
    if (
        (
            second is not None
            and (
                mode != 3
                or second.shape != x.shape
                or second.device != x.device
                or second.dtype != x.dtype
                or not second.is_contiguous()
            )
        )
        or lanes != 8
        or ((mode in (1, 2, 3)) != (extra is not None))
        or not 0 < groups <= 256
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or not 0 < x.numel() < 2**31
        or coeff.shape != (groups * 16,)
        or not coeff.is_contiguous()
        or coeff.dtype != x.dtype
        or coeff.device != x.device
        or (
            extra is not None
            and (
                extra.shape != (mask_shape if backward else x.shape)
                or extra.dtype != (torch.uint8 if backward else x.dtype)
                or extra.device != x.device
                or not extra.is_contiguous()
            )
        )
    ):
        raise ValueError("Unsupported affine transform layout")
    result = torch.empty_like(x)
    aux = None
    if mode in (0, 1):
        aux = x.new_empty(mask_shape, dtype=torch.uint8)
    elif mode == 3:
        aux = torch.empty_like(x)
    with torch.npu.device(x.device):
        build_affine()(
            active_stream(),
            x.data_ptr(),
            coeff.data_ptr(),
            extra.data_ptr() if extra is not None else None,
            result.data_ptr(),
            aux.data_ptr() if aux is not None else None,
            second.data_ptr() if second is not None else None,
            n,
            groups * 8,
            h * w,
            mode,
        )
    return result, aux
