"""Planar FP32 projections on the first two ResNet50 stages."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SRC = r"""
#include "kernel_operator.h"
using namespace AscendC;
template<int M,int N,int K>
__global__ __aicore__ void r_point(GM_ADDR X,GM_ADDR W,GM_ADDR Y,
 unsigned count,unsigned area,unsigned c,unsigned o){
 if ASCEND_IS_AIV {return;}
 TPipe p;
 TQue<TPosition::A1,1> a1;
 TQue<TPosition::B1,1> b1;
 TQue<TPosition::A2,1> a2;
 TQue<TPosition::B2,1> b2;
 TQue<TPosition::CO1,1> c0;
 p.InitBuffer(a1,1,M*c*4);
 p.InitBuffer(b1,2,N*K*4);
 p.InitBuffer(a2,2,M*K*4);
 p.InitBuffer(b2,2,N*K*4);
 p.InitBuffer(c0,2,M*N*4);
 GlobalTensor<float> x,w,y;
 x.SetGlobalBuffer((__gm__ float*)X);
 w.SetGlobalBuffer((__gm__ float*)W);
 y.SetGlobalBuffer((__gm__ float*)Y);
 SetHF32Mode(false);
 SetHF32TransMode(false);
 unsigned parts=(area+N-1)/N,groups=o/M,row=GetBlockIdx()%groups*M;
 auto wa=a1.AllocTensor<float>();
 Nd2NzParams map(1,M,c,0,c,M,1,0);
 DataCopy(wa,w[row*c],map);
 a1.EnQue(wa);
 auto ra=a1.DeQue<float>();
 for(unsigned t=GetBlockIdx();t<count*parts*groups;t+=GetBlockNum()){
    unsigned item=t/(parts*groups),col=(t/groups%parts)*N;
    unsigned valid=(area-col<N?area-col:N);
    auto acc=c0.AllocTensor<float>();
    for(unsigned k=0;k<c;k+=K){
       auto wb=b1.AllocTensor<float>();
       Nd2NzParams tile(1,16,valid,0,area,16,1,0);
       for(unsigned part=0;part<K;part+=16)
           DataCopy(wb[part*N],x[(item*c+k+part)*area+col],tile);
       b1.EnQue(wb);
       auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();
       LoadData2DParams loadA(0,K/8,M/16,0,0,false,0);
       for(int m=0;m<M/16;++m)LoadData(au[m*16*K],ra[k*M+m*128],loadA);
       auto rb=b1.DeQue<float>();
       LoadData2dTransposeParams tb(0,N/16,1,0,N/16-1);
       for(int j=0;j<K/16;++j)LoadDataWithTranspose(bu[j*N*16],rb[j*N*16],tb);
       a2.EnQue(au);b2.EnQue(bu);b1.FreeTensor(rb);
       auto a=a2.DeQue<float>(),b=b2.DeQue<float>();
       MmadParams mm;
       mm.m=M;mm.n=N;mm.k=K;mm.cmatrixInitVal=k==0;
       Mmad(acc,a,b,mm);
       a2.FreeTensor(a);b2.FreeTensor(b);
    }
    c0.EnQue(acc);auto ans=c0.DeQue<float>();
    FixpipeParamsV220 fix(valid,M,M,area,false);
    Fixpipe<float,float>(y[(item*o+row)*area+col],ans,fix);
    c0.FreeTensor(ans);
 }
 a1.FreeTensor(ra);
}
template<int M,int N,int K>
__global__ __aicore__ void planar_dw(GM_ADDR X,GM_ADDR G,GM_ADDR Y,
 unsigned batch,unsigned area,unsigned c,unsigned o){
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
 x.SetGlobalBuffer((__gm__ float*)X);g.SetGlobalBuffer((__gm__ float*)G);
 y.SetGlobalBuffer((__gm__ float*)Y);
 SetHF32Mode(false);SetHF32TransMode(false);
 unsigned cols=c/N,rows=o/M;
 for(unsigned t=GetBlockIdx();t<batch*cols*rows;t+=GetBlockNum()){
    unsigned b=t/(cols*rows),row=(t/cols%rows)*M,col=t%cols*N;
    auto acc=c0.AllocTensor<float>();
    for(unsigned k=0;k<area;k+=K){
        unsigned valid=area-k<K?area-k:K;
        auto wa=a1.AllocTensor<float>(),wb=b1.AllocTensor<float>();
        Nd2NzParams ma(1,M,valid,0,area,M,1,0);
        Nd2NzParams mb(1,N,valid,0,area,N,1,0);
        DataCopy(wa,g[(b*o+row)*area+k],ma);
        DataCopy(wb,x[(b*c+col)*area+k],mb);
        a1.EnQue(wa);b1.EnQue(wb);
        auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();
        auto ra=a1.DeQue<float>(),rb=b1.DeQue<float>();
        LoadData2DParams loadA(0,valid/8,M/16,0,0,false,0);
        for(int m=0;m<M/16;++m)LoadData(au[m*16*valid],ra[m*128],loadA);
        LoadData2DParams loadB(0,valid/8*N/16,1,0,0,false,0);
        LoadData(bu,rb,loadB);
        a2.EnQue(au);b2.EnQue(bu);
        a1.FreeTensor(ra);b1.FreeTensor(rb);
        auto a=a2.DeQue<float>(),d=b2.DeQue<float>();
        MmadParams mm;
        mm.m=M;mm.n=N;mm.k=valid;mm.cmatrixInitVal=k==0;
        Mmad(acc,a,d,mm);
        a2.FreeTensor(a);b2.FreeTensor(d);
    }
    c0.EnQue(acc);auto ans=c0.DeQue<float>();
    FixpipeParamsV220 fix(N,M,M,c,false);
    Fixpipe<float,float>(y[(b*o+row)*c+col],ans,fix);
    c0.FreeTensor(ans);
 }
}
extern "C" void point_train(void* st,unsigned char* x,unsigned char* w,unsigned char* y,
 unsigned b,unsigned area,unsigned c,unsigned o,unsigned mode){
 #define GO(m,nc,k) r_point<m,nc,k><<<24,nullptr,st>>>(x,w,y,b,area,c,o)
 if(mode==2){GO(128,128,64);}
 else if(mode==4){GO(64,256,32);}
 else if(mode==5){GO(128,128,32);}
 else if(mode==6){planar_dw<64,64,128><<<24,nullptr,st>>>(x,w,y,b,area,c,o);}

 #undef GO
}
"""


@lru_cache(maxsize=1)
def build():
    signature = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 5
    return compile_kernel(_SRC, "point_train", signature)


# Include reverse pairs for the input gradients. The 28x28 forward only
# takes the 512-channel input and keeps CANN's weight-gradient reduction.
_MODES = {
    (64, 256, 56): 5,
    (256, 64, 56): 4,
    (256, 128, 56): 2,
    (128, 256, 56): 2,
    (128, 512, 28): 2,
    (512, 128, 28): 2,
    (64, 64, 56): 4,
}


def _point(x, w):
    n, c, h, r = x.shape
    o = w.size(0)
    y = x.new_empty(n, o, h, r)
    build()(
        active_stream(),
        x.data_ptr(),
        w.data_ptr(),
        y.data_ptr(),
        n,
        h * r,
        c,
        o,
        _MODES[c, o, h],
    )
    return y


def _weights(x, g):
    n, c, h, w = x.shape
    o = g.size(1)
    out = x.new_empty(n, o, c)
    build()(
        active_stream(), x.data_ptr(), g.data_ptr(), out.data_ptr(), n, h * w, c, o, 6
    )
    return out.sum(0)


class _Point(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _point(x, w.flatten(1))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.contiguous()
        if not _plain_grid(g):
            g = g.clone(memory_format=torch.contiguous_format)
            if not _plain_grid(g):
                gx, gw, _ = torch.ops.aten.convolution_backward(
                    g,
                    x,
                    w,
                    None,
                    [1, 1],
                    [0, 0],
                    [1, 1],
                    False,
                    [0, 0],
                    1,
                    [True, True, False],
                )
                return gx, gw
        gx = _point(g, w.flatten(1).T.contiguous())
        if x.size(2) == 28:
            _, gw, _ = torch.ops.aten.convolution_backward(
                g,
                x,
                w,
                None,
                [1, 1],
                [0, 0],
                [1, 1],
                False,
                [0, 0],
                1,
                [False, True, False],
            )
        elif x.size(1) == g.size(1) == 64:
            gw = _weights(x, g).view_as(w)
        else:
            gw = torch.bmm(g.flatten(2), x.flatten(2).transpose(1, 2)).sum(0).view_as(w)
        return gx, gw


def project(x, w):
    n, c, h, r = x.shape
    if (
        n == 64
        and r == h
        and (c, w.size(0), h) in _MODES
        and h in (56, 28)
        and (h == 56 or c == 512)
        and w.shape[1:] == (c, 1, 1)
        and w.device == x.device
        and w.dtype == x.dtype == torch.float32
        and x.is_contiguous()
        and w.is_contiguous()
        and _plain_grid(x)
        and _plain_grid(w)
        and build() is not None
    ):
        with torch.npu.device(x.device):
            return _Point.apply(x, w)
    return None
