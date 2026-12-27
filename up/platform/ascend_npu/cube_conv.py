"""910B2C 1x1 and 3x3 convolutions with FP32 storage, optional HF32, bias and ReLU."""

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
// For 3x3 use one group of eight channels (9 * 8) per K step.
// For 1x1 the width of the channel tile is 16, 32 or 64.
template<int M,int N,int K,bool HF,bool Residual=false,bool Depth=false,bool Planar=false>
__global__ __aicore__ void cube_conv(GM_ADDR X,GM_ADDR Weights,GM_ADDR Bias,GM_ADDR Y,
                                      unsigned count,unsigned channels,unsigned H,unsigned W,unsigned st,
                                      unsigned out,unsigned mode,GM_ADDR Skip,GM_ADDR Eye,unsigned split,unsigned pitch){
    if ASCEND_IS_AIV {return;}
    constexpr bool spatial = K == 72;
    constexpr int width = spatial ? 8 : K;
    TPipe p;
    TQue<TPosition::A1,1> a1;
    TQue<TPosition::B1,1> b1;
    TBuf<TPosition::C1> d1;
    TQue<TPosition::A2,1> a2;
    TQue<TPosition::B2,1> b2;
    TBuf<TPosition::C2> d2;
    TQue<TPosition::CO1,1> c0;
    p.InitBuffer(a1,2,(spatial ? 1024*8 : M*K)*4);
    p.InitBuffer(b1,2,N*K*4);
    p.InitBuffer(d1,512);
    p.InitBuffer(a2,2,M*K*4);
    p.InitBuffer(b2,2,N*K*4);
    p.InitBuffer(d2,512);
    p.InitBuffer(c0,2,M*N*4);
    auto dd=d1.Get<float>();auto d=d2.Get<float>();
    GlobalTensor<float> x,w,y,bias,skip,eye;
    if (Residual || split){
        skip.SetGlobalBuffer((__gm__ float*)Skip);
        eye.SetGlobalBuffer((__gm__ float*)Eye);
    }
    x.SetGlobalBuffer((__gm__ float*)X);
    w.SetGlobalBuffer((__gm__ float*)Weights);
    y.SetGlobalBuffer((__gm__ float*)Y);
    bias.SetGlobalBuffer((__gm__ float*)Bias);
    // A YOLO branch can be a channel view with gaps between consecutive images.
    bool relu=mode&1;
    bool add=mode&2;
    SetHF32Mode(HF && !Residual);
    SetHF32TransMode(false);
    const unsigned oh=(H+st-1)/st,ow=(W+st-1)/st;
    unsigned tileH=ow>M?1:M/ow,tileW=ow>M?M:ow;
    unsigned inSize=H*W,size=oh*ow;
    unsigned rows=spatial ? (oh+tileH-1)/tileH : (size+M-1)/M;
    unsigned cols=spatial ? (ow+tileW-1)/tileW : 1;
    unsigned tilesN=out/N;
    // When every pass visits the same output tile, its filter can stay in L1.
    // Bound the resident slice to 288 KiB, leaving space for both input buffers.
    const unsigned repeat=channels/8*(spatial?9:1);
    const bool pin=!Residual && !Depth && !Planar && !split &&
            ((HF && count==2 && out<=1024) || (!HF && count==16 && spatial && channels<=128)) &&
            GetBlockNum()%tilesN==0 && repeat*N<=9216 && count*rows*cols*tilesN>=96;
    TQue<TPosition::B1,1> resident;
    LocalTensor<float> filter;
    if(pin){
        p.InitBuffer(resident,1,repeat*N*8*sizeof(float));
        auto block=resident.AllocTensor<float>();
        DataCopyParams cp{(uint16_t)repeat,N,(uint16_t)(out-N),0};
        DataCopy(block,w[GetBlockIdx()%tilesN*N*8],cp);
        resident.EnQue(block);filter=resident.DeQue<float>();
    }
    for(unsigned t=GetBlockIdx();t<count*rows*cols*tilesN;t+=GetBlockNum()){
        unsigned item=t/(rows*cols*tilesN);
        unsigned y0=spatial ? (t/tilesN/cols%rows)*tileH : 0;
        unsigned x0=spatial ? (t/tilesN%cols)*tileW : 0;
        unsigned validH=(oh-y0<tileH?oh-y0:tileH),validW=(ow-x0<tileW?ow-x0:tileW);
        if constexpr(spatial && M==112 && N==64 && !Depth) {
            // A last tile shorter than 49 would serialize every consecutive Mmad.
            // Move the boundary left so the final two tiles each have 49 or more pixels.
            const unsigned tail=ow%M;
            if(ow>M && tail && tail<=48){
                if(x0+tail==ow){x0=ow-64;validW=64;}
                else if(x0+M+tail==ow)validW=M+tail-64;
            }
        }
        unsigned col=(t%tilesN)*N;
        unsigned row=spatial ? y0*ow+x0 : (t/tilesN%rows)*M;
        unsigned valid=spatial ? validH*validW : (size-row<M?size-row:M);
        unsigned u=spatial ? (valid+15)/16*16 : M;
        // Each spatial patch fits in 1024 pixels including its halo.
        // A short row uses a partial tile with explicit zero padding.
        unsigned top=y0?0:1,left=x0?0:1;
        unsigned sy=y0*st+top-1,sx=x0*st+left-1;
        unsigned right=(x0+validW-1)*st+2>W?1:0,bottom=(y0+validH-1)*st+2>H?1:0;
        unsigned h=(validH-1)*st+3-top-bottom,wid=(validW-1)*st+3-left-right;
        uint8_t pad[4]={(uint8_t)left,(uint8_t)right,(uint8_t)top,(uint8_t)bottom};
        LoadData3DParamsV2<float> im(pad,h,wid,8,K,valid,0,0,st,st,3,3,1,1,false,false,0.f);
        auto c=c0.AllocTensor<float>();
        if(add)DataCopy(dd,bias[col],N);
        for(unsigned k=0;k<(Depth ? N : channels)+(Residual ? N:0);k+=width) {
            const bool tail = Residual && k>=channels;
            auto ar=a1.AllocTensor<float>();
            if constexpr (spatial) {
                DataCopyParams cpA{(uint16_t)h,(uint16_t)wid,(uint16_t)(W-wid),0};
                DataCopy(ar,x[item*pitch+(k+(Depth ? col:0))*inSize+(sy*W+sx)*8],cpA);
            } else {
                unsigned base=tail ? item*out*size+row*8+(col+k-channels)*size : item*pitch+row*8+k*size;
                // A projection can continue on a second feature map without a concat buffer.
                bool side=split && k>=split;
                if(side) base=item*(channels-split)*size+row*8+(k-split)*size;
                if (size < 65536) {
                    DataCopyParams leftA{K/8,(uint16_t)valid,(uint16_t)(size-valid),(uint16_t)(M-valid)};
                    if(tail||side)DataCopy(ar,skip[base],leftA);
                    else DataCopy(ar,x[base],leftA);
                } else {
                    for(int j=0;j<K/8;j++){
                        if(tail||side)DataCopy(ar[j*M*8],skip[base+j*size*8],valid*8);
                        else DataCopy(ar[j*M*8],x[base+j*size*8],valid*8);
                    }
                }
            }
            a1.EnQue(ar);
            LocalTensor<float> bb;
            if(pin)bb=filter[k*(spatial?9:1)*N];
            else {
                auto br=b1.AllocTensor<float>();
                DataCopyParams rightB{K/8,N,static_cast<uint16_t>(out-N),0};
                if(tail)DataCopy(br,eye[(k-channels)*N],K*N);
                else DataCopy(br,w[k*(spatial ? 9 : 1)*out+col*8],rightB);
                b1.EnQue(br);
                bb=b1.DeQue<float>();
            }
            auto aa=a1.DeQue<float>();
            auto au=a2.AllocTensor<float>(),bu=b2.AllocTensor<float>();

            LoadData2DParams loadB(0,K*N/128,1,0,0,false,0);
            if constexpr (spatial) {
                LoadData(au,aa,im);
            } else {
                LoadData2DParams loadA(0,K/8,M/16,0,0,false,0);
                for(int m=0;m<M/16;++m)LoadData(au[m*16*K],aa[m*128],loadA);
            }
            LoadData(bu,bb,loadB);
            if(!k&&add){
                DataCopyParams cp{1,N/16,0,0};
                DataCopy(d,dd,cp);
            }
            a2.EnQue(au);b2.EnQue(bu);
            a1.FreeTensor(aa);if(!pin)b1.FreeTensor(bb);
            auto a=a2.DeQue<float>(),b=b2.DeQue<float>();
            MmadParams mm;
            mm.isBias=(k==0&&add);
            mm.m=u;mm.n=N;mm.k=K;
            mm.cmatrixInitVal=(k==0&&!add);
            mm.cmatrixSource=(k==0&&add);
            // Add the skip tile to the live accumulator before ReLU.
            // Its identity projection is always FP32, including in HF32 mode.
            if constexpr(Residual && HF){
                if(k==0 || k==channels){
                    PipeBarrier<PIPE_M>();
                    SetHF32Mode(k==0);
                }
            }
            // Short tiles cannot overlap consecutive updates to the same accumulator.
            if(u*N<4096)PipeBarrier<PIPE_ALL>();
            if(add&&!k)Mmad(c,a,b,d,mm);
            else Mmad(c,a,b,mm);
            if(u*N<4096)PipeBarrier<PIPE_ALL>();
            a2.FreeTensor(a);b2.FreeTensor(b);
        }
        c0.EnQue(c);auto ans=c0.DeQue<float>();
        if constexpr(Planar) {
            FixpipeParamsV220 fix(N,valid,u,out,false);
            Fixpipe<float,float>(y[(item*size+row)*out+col],ans,fix);
        } else {
            FixpipeParamsV220 fix(N,valid,u,size,relu);
            fix.isChannelSplit=true;
            Fixpipe<float,float,CFG_NZ>(y[item*out*size+row*8+col*size],ans,fix);
        }
        c0.FreeTensor(ans);
        if(add){fence<HardEvent::M_MTE1>();fence<HardEvent::MTE1_MTE2>();}
    }
    if(pin)resident.FreeTensor(filter);
    SetHF32Mode(false);
    SetHF32TransMode(false);
}

template<bool HF>
void select_tile(void* stream, unsigned char*x,unsigned char*w,unsigned char*b,unsigned char*y,
                 unsigned batch,unsigned c,unsigned h,unsigned width,unsigned str,unsigned o,
                 unsigned opt,unsigned kernel,unsigned char*rhs,unsigned split,unsigned pitch) {
    #define GO(m,n,k) cube_conv<m,n,k,HF><<<24,nullptr,stream>>>(x,w,b,y,batch,c,h,width,str,o,opt,rhs,nullptr,split,pitch)
    if(split%32) {if(o%32){GO(128,16,16);}else{GO(128,32,16);}}
    else if(kernel==3) {
        if(o%64) {GO(112,32,72);}
        else if((h+str-1)/str<=7) {GO(64,64,72);}
        else {GO(112,64,72);}
    } else if(c%64==0 && o%64==0 && split%64==0) {
        if(o%128==0 && h*width<=64) {GO(64,128,64);}
        else if(o<c || o%128) {GO(128,64,64);}
        else {GO(128,128,64);}
    } else if(c%32==0 && o%32==0) {
        if(o%128==0) {GO(128,128,32);}
        else if(o%64==0) {GO(128,64,32);}
        else {GO(128,32,32);}
    } else if(o%32==0) {GO(128,32,16);}
    else {GO(128,16,16);}
    #undef GO
}

extern "C" void packed_forward(void* stream, unsigned char*x,unsigned char*w,unsigned char*b,unsigned char*y,
                               unsigned batch,unsigned c,unsigned h,unsigned width,unsigned str,unsigned o,
                               unsigned opt,unsigned kernel,unsigned char*extra,unsigned char*eye,
                               unsigned split,unsigned pitch) {
    // A 64-channel diagonal tile implements the grouped spatial filter.
    if (opt & 8) {
        cube_conv<112,64,72,true,false,true><<<24,nullptr,stream>>>(
            x,w,b,y,batch,c,h,width,str,o,opt,nullptr,nullptr,0,pitch);
        return;
    }
    // The last projection writes a row per anchor directly to global memory.
    if (opt & 16) {
        if (o==16) cube_conv<256,16,32,true,false,false,true><<<24,nullptr,stream>>>(
            x,w,b,y,batch,c,h,width,str,o,opt,nullptr,nullptr,0,pitch);
        else cube_conv<128,80,64,true,false,false,true><<<24,nullptr,stream>>>(
            x,w,b,y,batch,c,h,width,str,o,opt,nullptr,nullptr,0,pitch);
        return;
    }
    if (eye) {
        cube_conv<128,128,64,true,true><<<24,nullptr,stream>>>(
            x,w,b,y,batch,c,h,width,str,o,opt,extra,eye,0,pitch);
        return;
    }
    if (opt & 4) select_tile<true>(stream,x,w,b,y,batch,c,h,width,str,o,opt,kernel,extra,split,pitch);
    else select_tile<false>(stream,x,w,b,y,batch,c,h,width,str,o,opt,kernel,extra,split,pitch);
}
"""


@lru_cache(maxsize=1)
def build_cube():
    return compile_kernel(
        _SOURCE,
        "packed_forward",
        [ctypes.c_void_p] * 5
        + [ctypes.c_uint32] * 8
        + [ctypes.c_void_p] * 2
        + [ctypes.c_uint32] * 2,
    )


def convolve(x, weight, bias, y, shape, *, hf32, relu, residual=None, right=None):
    """Use the packed convolution buffers. Reject unsupported shapes before launch."""
    n, c, h, w, o, k, s, p = shape
    if c == 3 and k == 3 and hf32:
        # The RGB input and its filter both have five explicit zero lanes.
        c = 8
    point = (k, s, p) == (1, 1, 0) and c % 16 == o % 16 == 0
    spatial = (k, p) == (3, 1) and s in (1, 2) and c % 8 == o % 32 == 0
    left = x.size(1) * 8
    split = 0
    if right is not None:
        if not (
            point
            and residual is None
            and hf32
            and 0 < left < c
            and left % 16 == 0
            and right.shape == (n, (c - left) // 8, h, w, 8)
            and right.device == x.device
            and right.dtype == x.dtype
            and right.is_contiguous()
        ):
            return False
        split = left
    elif c != left:
        return False
    if (
        not (point or spatial)
        or max(h, w) > 2048
        or min(n, c, h, w, o) <= 0
        or x.device.type != "npu"
        or x.shape != (n, left // 8, h, w, 8)
        or y.shape != (n, o // 8, (h + s - 1) // s, (w + s - 1) // s, 8)
        or x.stride()[1:] != (h * w * 8, w * 8, 8, 1)
        or x.stride(0) < left * h * w
        or n * x.stride(0) >= 2**32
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
        or weight.shape != (c // 8 * k * k, o // 16, 16, 8)
        or not weight.is_contiguous()
        or not y.is_contiguous()
    ):
        return False
    skip = right
    identity = None
    if residual is not None:
        skip, identity = residual
        if not (
            hf32
            and relu
            and point
            and bias is not None
            and c % 64 == o % 128 == 0
            and skip.shape == y.shape
            and identity.shape == (16, 8, 16, 8)
            and all(
                t.device == x.device and t.dtype == x.dtype and t.is_contiguous()
                for t in residual
            )
        ):
            return False
    fn = build_cube()
    if fn is None:
        return False
    opt = 4 * int(hf32) + 2 * int(bias is not None) + int(relu)
    fn(
        active_stream(),
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr() if bias is not None else None,
        y.data_ptr(),
        n,
        c,
        h,
        w,
        s,
        o,
        opt,
        k,
        skip.data_ptr() if skip is not None else None,
        identity.data_ptr() if identity is not None else None,
        split,
        x.stride(0),
    )
    return True


def project_head(x, weight, bias, channels, *, depthwise):
    """YOLO one-to-one head. The 4 box coordinates occupy the first 4 of 16 lanes."""
    n, groups, h, w, lanes = x.shape
    c = groups * lanes
    out = max(16, channels)
    depth = depthwise and c == out == channels and c in (128, 256, 512)
    last = not depthwise and (c, channels) in ((32, 4), (128, 80))
    if not (
        (depth or last)
        and n == 8
        and lanes == 8
        and h == w
        and h in (20, 40, 80)
        and x.device.type == "npu"
        and torch.npu.conv.allow_hf32
        and weight.shape == (72 if depth else c // 8, out // 16, 16, 8)
        and bias.shape == (out,)
        and all(
            t.is_contiguous() and t.device == x.device and t.dtype == torch.float32
            for t in (x, weight, bias)
        )
    ):
        raise ValueError("Unexpected YOLO prediction layout")
    y = torch.empty_like(x) if depth else x.new_empty((n, h * w, out))
    mode = 4 | 2 | (8 if depth else 16)
    build_cube()(
        active_stream(),
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        y.data_ptr(),
        n,
        c,
        h,
        w,
        1,
        out,
        mode,
        3 if depth else 1,
        None,
        None,
        0,
        x.stride(0),
    )
    return y if depth else y[:, :, :channels]
