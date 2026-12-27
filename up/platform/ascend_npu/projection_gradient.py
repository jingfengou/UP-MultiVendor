"""Weight gradients for 910B2C projections with explicit eight-channel lanes."""

import ctypes
from functools import lru_cache

from .compiler import active_stream, compile_kernel

_GRAD = r"""
#include "kernel_operator.h"
using namespace AscendC;
#if UP_USE_HF32
#define PROJECT_DW one_dw
#else
#define PROJECT_DW res_dw32
#endif
template<int M,int N,int K>
__global__ __aicore__ void PROJECT_DW(GM_ADDR X,GM_ADDR G,GM_ADDR Y,
        unsigned batch,unsigned c,unsigned area,unsigned o,unsigned parts){
 if ASCEND_IS_AIV {return;}
 TPipe p;
 TQue<TPosition::A1,1> a1;
 TQue<TPosition::B1,1> b1;
 TQue<TPosition::A2,1> a2;
 TQue<TPosition::B2,1> b2;
 TQue<TPosition::CO1,1> c0;
 p.InitBuffer(a1,2,M*K*4);
 p.InitBuffer(b1,2,N*K*4);
 p.InitBuffer(a2,2,M*K*4);
 p.InitBuffer(b2,2,N*K*4);
 p.InitBuffer(c0,2,M*N*4);
 GlobalTensor<float> x,g,y;
 x.SetGlobalBuffer((__gm__ float*)X);g.SetGlobalBuffer((__gm__ float*)G);y.SetGlobalBuffer((__gm__ float*)Y);
 unsigned ct=c/N,ot=o/M,steps=(area+K-1)/K;
 SetHF32Mode(UP_USE_HF32);SetHF32TransMode(false);
 for(unsigned t=GetBlockIdx();t<ct*ot*parts;t+=GetBlockNum()){
     unsigned row=(t/ct)%ot*M,col=t%ct*N,id=t/(ct*ot);
     unsigned lo=(id*(steps*batch))/parts,hi=((id+1)*(steps*batch))/parts;
     auto out=c0.AllocTensor<float>();
     for(unsigned it=lo;it<hi;++it){
         unsigned item=it/steps,first=it%steps*K;
         unsigned valid=area-first<K?area-first:K;
         auto ra=a1.AllocTensor<float>(),rb=b1.AllocTensor<float>();
         if(valid<K){
             InitConstValue(ra,InitConstValueParams<float>(1,M*K/8,0,0.0f));
             InitConstValue(rb,InitConstValueParams<float>(1,N*K/8,0,0.0f));
             PipeBarrier<PIPE_MTE2>();
         }
         for(unsigned k=0;k<valid;k+=16){
             unsigned z=(valid-k<16?valid-k:16);
             DataCopyParams ca{M/8,(uint16_t)z,(uint16_t)(area-z),(uint16_t)(16-z)};
             DataCopyParams cb{N/8,(uint16_t)z,(uint16_t)(area-z),(uint16_t)(16-z)};
             DataCopy(ra[k*M],g[(item*o+row)*area+(first+k)*8],ca);
             DataCopy(rb[k*N],x[(item*c+col)*area+(first+k)*8],cb);
         }
         a1.EnQue(ra);b1.EnQue(rb);
         auto aa=a1.DeQue<float>(),bb=b1.DeQue<float>();
         auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();
         // Each pair of 16x8 tiles forms one 16x16 transpose in L0.
         unsigned count=K/16;
         LoadData2dTransposeParams ta(0,count,M/16,1,0),tb(0,N/16,1,0,N/16-1);
         for(int m=0;m<M/16;++m)LoadDataWithTranspose(au[m*K*16],aa[m*256],ta);
         for(int k=0;k<count;++k)LoadDataWithTranspose(bu[k*N*16],bb[k*N*16],tb);
         a2.EnQue(au);b2.EnQue(bu);
         a1.FreeTensor(aa);b1.FreeTensor(bb);
         auto a=a2.DeQue<float>(),b=b2.DeQue<float>();
         MmadParams mm;
         mm.m=M;mm.n=N;mm.k=K;mm.cmatrixInitVal=(it==lo);
         Mmad(out,a,b,mm);
         a2.FreeTensor(a);b2.FreeTensor(b);
     }
     c0.EnQue(out);auto ans=c0.DeQue<float>();
     FixpipeParamsV220 fix(N,M,M,c,false);
     Fixpipe<float,float>(y[(id*o+row)*c+col],ans,fix);
     c0.FreeTensor(ans);
 }
 SetHF32Mode(false);
}

extern "C" void projection_grad(void* stream,unsigned char* x,unsigned char* g,unsigned char* y,
        unsigned batch,unsigned c,unsigned area,unsigned o,unsigned parts,unsigned m,unsigned n){
 #define GO(a,b) PROJECT_DW<a,b,64><<<24,nullptr,stream>>>(x,g,y,batch,c,area,o,parts)
 if(m==64){GO(64,64);}
 else if(n==128){GO(128,128);}
 else {GO(128,64);}
 #undef GO
}

"""


@lru_cache(maxsize=2)
def build_gradient(*, hf32=True):
    return compile_kernel(
        f"#define UP_USE_HF32 {int(hf32)}\n" + _GRAD,
        "projection_grad",
        [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 7,
    )


def weight_gradient(x, grad, *, hf32=True):
    """Multiply grad.T by x over batch and spatial positions in 64-pixel tiles."""
    batch, groups, h, w, _ = x.shape
    c, o = groups * 8, grad.size(1) * 8
    m = 128 if o >= 128 else 64
    n = 128 if min(c, o) >= 128 else 64
    tiles = (o // m) * (c // n)
    pieces = min(batch * ((h * w + 63) // 64), max(1, 48 // tiles))
    result = x.new_empty((pieces, o, c))
    build_gradient(hf32=hf32)(
        active_stream(),
        x.data_ptr(),
        grad.data_ptr(),
        result.data_ptr(),
        batch,
        c,
        h * w,
        o,
        pieces,
        m,
        n,
    )
    return result[0] if pieces == 1 else result.sum(0)
