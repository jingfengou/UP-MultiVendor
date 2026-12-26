"""FP32 pointwise projection for 910B2C, with optional bias and ReLU."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E>
__aicore__ inline void fence() {SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}
// M rows of the flattened image, N output channels and K input channels.
// The tensor queues alternate buffers between DMA, matrix load and Mmad.
template<int M,int N,int K>
__global__ __aicore__ void pipe_project(GM_ADDR X,GM_ADDR W,GM_ADDR Bias,GM_ADDR Y,
                                      unsigned count,unsigned channels,unsigned size,
                                      unsigned out,unsigned mode){
    if ASCEND_IS_AIV {return;}
    TPipe p;
    TQue<TPosition::A1,1> a1;
    TQue<TPosition::B1,1> b1;
    TBuf<TPosition::C1> d1;
    TQue<TPosition::A2,1> a2;
    TQue<TPosition::B2,1> b2;
    TBuf<TPosition::C2> d2;
    TQue<TPosition::CO1,1> c0;
    p.InitBuffer(a1,2,M*K*4);
    p.InitBuffer(b1,2,N*K*4);
    p.InitBuffer(d1,512);
    p.InitBuffer(a2,2,M*K*4);
    p.InitBuffer(b2,2,N*K*4);
    p.InitBuffer(d2,512);
    p.InitBuffer(c0,2,M*N*4);
    auto dd=d1.Get<float>();auto d=d2.Get<float>();
    GlobalTensor<float> x,w,y,bias;
    x.SetGlobalBuffer((__gm__ float*)X);
    w.SetGlobalBuffer((__gm__ float*)W);
    y.SetGlobalBuffer((__gm__ float*)Y);
    bias.SetGlobalBuffer((__gm__ float*)Bias);
    bool relu=mode&1;
    bool add=mode&2;
    SetHF32Mode(false);
    SetHF32TransMode(false);
    unsigned tilesM=(size+M-1)/M;
    unsigned tilesN=out/N;
    // Keep the last partial tile inside the image. Fixpipe writes only valid rows.
    for(unsigned t=GetBlockIdx();t<count*tilesM*tilesN;t+=GetBlockNum()){
        unsigned item=t/(tilesM*tilesN);
        unsigned row=(t/tilesN%tilesM)*M;
        unsigned col=(t%tilesN)*N;
        unsigned valid=(size-row<M?size-row:M);
        auto c=c0.AllocTensor<float>();
        if(add)DataCopy(dd,bias[col],N);
        for(unsigned k=0;k<channels;k+=K) {
            auto ar=a1.AllocTensor<float>(),br=b1.AllocTensor<float>();
            DataCopyParams left{K/8,static_cast<uint16_t>(valid),static_cast<uint16_t>(size-valid),static_cast<uint16_t>(M-valid)};
            unsigned base=item*channels*size+row*8+k*size;
            if (size < 65536) DataCopy(ar,x[base],left);
            else {
                for(int p=0;p<K/8;p++) DataCopy(ar[p*M*8],x[base+p*size*8],valid*8);
            }
            DataCopyParams right{K/8,N,static_cast<uint16_t>(out-N),0};
            DataCopy(br,w[k*out+col*8],right);
            a1.EnQue(ar);b1.EnQue(br);
            auto aa=a1.DeQue<float>(),bb=b1.DeQue<float>();
            auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();
            LoadData2DParams loadA(0,K/8,M/16,0,0,false,0);
            LoadData2DParams loadB(0,K*N/128,1,0,0,false,0);
            for(int m=0;m<M/16;++m)LoadData(au[m*16*K],aa[m*128],loadA);
            LoadData(bu,bb,loadB);
            if(!k&&add){
                DataCopyParams cp{1,N/16,0,0};
                DataCopy(d,dd,cp);
            }
            a2.EnQue(au);b2.EnQue(bu);
            a1.FreeTensor(aa);b1.FreeTensor(bb);
            auto a=a2.DeQue<float>(),b=b2.DeQue<float>();
            MmadParams mm;
            mm.isBias=(k==0&&add);
            mm.m=M;mm.n=N;mm.k=K;
            mm.cmatrixInitVal=(k==0&&!add);
            mm.cmatrixSource=(k==0&&add);
            if(add&&!k)Mmad(c,a,b,d,mm);
            else Mmad(c,a,b,mm);
            a2.FreeTensor(a);b2.FreeTensor(b);
        }
        // Emit two 8-lane blocks per 16-channel result, optionally with ReLU.
        c0.EnQue(c);auto ans=c0.DeQue<float>();
        FixpipeParamsV220 fix(N,valid,M,size,relu);
        fix.isChannelSplit=true;
        Fixpipe<float,float,CFG_NZ>(y[item*out*size+row*8+col*size],ans,fix);
        c0.FreeTensor(ans);
        if(add){fence<HardEvent::M_MTE1>();fence<HardEvent::MTE1_MTE2>();}
    }
    SetHF32Mode(false);
    SetHF32TransMode(false);
}
extern "C" void pointwise_fp32(void* stream, unsigned char*x, unsigned char*w,
                                  unsigned char*b, unsigned char*y,
                                  unsigned batch, unsigned c, unsigned s, unsigned o,
                                  unsigned opt) {
    if (o%128 == 0 && s<=64) {
        pipe_project<64,128,64><<<24,nullptr,stream>>>(x,w,b,y,batch,c,s,o,opt);
    } else if (o<c || o%128) {
        pipe_project<128,64,64><<<24,nullptr,stream>>>(x,w,b,y,batch,c,s,o,opt);
    } else {
        pipe_project<128,128,64><<<24,nullptr,stream>>>(x,w,b,y,batch,c,s,o,opt);
    }
}
"""


@lru_cache(maxsize=1)
def _pointwise():
    return compile_kernel(
        _SOURCE, "pointwise_fp32", [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 5
    )


def project(x, weight, bias, y, shape, relu):
    """Use the packed convolution buffers. Reject unsupported shapes before launch."""
    n, c, h, w, o, k, s, p = shape
    if (
        (k, s, p) != (1, 1, 0)
        or c % 64
        or o % 64
        or min(n, c, h, w, o) <= 0
        or x.device.type != "npu"
        or x.shape != (n, c // 8, h, w, 8)
        or y.shape != (n, o // 8, h, w, 8)
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or weight.device != x.device
        or y.device != x.device
        or weight.dtype != x.dtype
        or y.dtype != x.dtype
        or (
            bias is not None
            and (
                bias.device != x.device
                or bias.dtype != x.dtype
                or bias.shape != (o,)
                or not bias.is_contiguous()
            )
        )
        or o > 65535
        or max(x.numel(), y.numel(), weight.numel()) >= 2**31
        or weight.shape != (c // 8, o // 16, 16, 8)
        or not weight.is_contiguous()
        or not y.is_contiguous()
    ):
        return False
    fn = _pointwise()
    if fn is None:
        return False
    opt = 2 * int(bias is not None) + int(relu)
    fn(
        active_stream(),
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr() if bias is not None else None,
        y.data_ptr(),
        n,
        c,
        h * w,
        o,
        opt,
    )
    return True
