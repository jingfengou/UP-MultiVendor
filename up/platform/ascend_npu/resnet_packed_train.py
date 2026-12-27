"""Blocked FP32 training of the final two stages in the 64-image FAIR recipe."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck, ResNet

from . import packed_conv, projection_gradient
from .compiler import active_stream, compile_kernel
from .cube_conv import build_cube
from .packed_conv import Packed, build_conv, pack, unpack
from .subsample import _plain_grid, subsample_packed

# Each block handles a multiple of 49 pixels, independent of the C8 channel
# group. Modes 0, 8 produce the forward statistics. Modes 3/7, 9 reduce
# parameter gradients. The other modes apply the corresponding transform.
_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t rows=784,L=rows*8,Pitch=L+128,Bytes=Pitch/8;
template<HardEvent E>
__aicore__ inline void fence(){ SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }

template<uint32_t K>
__aicore__ inline void sum(const LocalTensor<float>& v){
    if constexpr(K>1) {
        if constexpr(K&1)Add(v,v,v[(K-1)*8],8);
        Add(v,v,v[K/2*8],K/2*8);
        sum<K/2>(v);
    }
}
}

// Divide 56,28,14,7 grids into fixed 784-pixel slices per channel group.
template<bool Back,bool Raw=false>
__global__ __aicore__ void bn8_partial_pipe(GM_ADDR X,GM_ADDR Y,GM_ADDR G,GM_ADDR Stats,
                                      GM_ADDR Part,GM_ADDR Dr,uint32_t pieces,uint32_t c,uint32_t hw) {
    GlobalTensor<float> x,y,g,stats,part,dr;
    x.SetGlobalBuffer((__gm__ float*)X);
    y.SetGlobalBuffer((__gm__ float*)Y);
    GlobalTensor<uint8_t> gates;
    gates.SetGlobalBuffer((__gm__ uint8_t*)Y);
    g.SetGlobalBuffer((__gm__ float*)G);
    stats.SetGlobalBuffer((__gm__ float*)Stats);
    part.SetGlobalBuffer((__gm__ float*)Part);
    dr.SetGlobalBuffer((__gm__ float*)Dr);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;

    constexpr unsigned Stride=L+128;
    pipe.InitBuffer(buf,(6*Stride+512+2*c)*4);
    auto mem=buf.Get<float>();
    auto ab=mem[6*Stride];
    auto masks=mem[6*Stride+2*c].ReinterpretCast<uint8_t>();
    if constexpr(Back){
        DataCopy(ab,stats,c);
        fence<HardEvent::MTE2_V>();
    }
    uint32_t take=hw>=rows?rows:hw;
    uint16_t count=rows/take;
    uint32_t sections=hw/take;
    DataCopyExtParams io{count,take*32,(c-8)*hw*4,0,0};
    DataCopyExtParams save{count,take*32,0,(c-8)*hw*4,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.0f};
    BinaryRepeatParams broad(1,1,0,8,8,0);

    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    uint32_t turn=0;

    for(uint32_t t=GetBlockIdx();t<pieces*c/8;t+=GetBlockNum()){
        int id=turn++%2;
        auto a=mem[id*3*Stride];
        auto s=a[Stride];
        auto d=a[2*Stride];
        auto bits=masks[id*Bytes];
        uint32_t segment=t/(c/8);
        uint32_t ch=t*8-segment*c;
        uint32_t off=(segment/sections)*count*c*hw+ch*hw+(segment%sections)*L;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopyPad(a,x[off],io,pad);
        if constexpr(Back){
            if constexpr(Raw)DataCopyPad(s,y[off],io,pad);
            else DataCopy(bits,gates[t*Bytes],Bytes);
            if constexpr(!Raw)DataCopyPad(d,g[off],io,pad);
        }
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        if constexpr(Back){
            if constexpr(!Raw){
                Duplicate(d[L],0.f,128);
                Select(s,bits,d,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,Stride);
                SetFlag<HardEvent::V_MTE3>(id);
                WaitFlag<HardEvent::V_MTE3>(id);
                DataCopyPad(dr[off],s,save);
            }
            Sub(a,a,ab[ch],64,L/64,broad);
            Mul(a,a,s,L);
            Add(d,s,s[L/2],L/2);
            sum<rows/2>(d);
        }else{
            Mul(d,a,a,L);
            sum<rows>(d);
        }
        sum<rows>(a);
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        if constexpr(Back){
            DataCopy(part[t*8],d,8);
            DataCopy(part[t*8+pieces*c],a,8);
        }else{
            DataCopy(part[t*8],a,8);
            DataCopy(part[t*8+pieces*c],d,8);
        }

        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
template<bool Back,bool Skip,bool Raw=false>
__global__ __aicore__ void bn8_apply_pipe(GM_ADDR X,GM_ADDR Y,GM_ADDR Extra,GM_ADDR Params,
                                   GM_ADDR Z,uint32_t c,uint32_t hw,uint32_t jobs) {
    GlobalTensor<float> x,y,extra,z,params;
    x.SetGlobalBuffer((__gm__ float*)X);
    y.SetGlobalBuffer((__gm__ float*)Y);
    GlobalTensor<uint8_t> gates;
    gates.SetGlobalBuffer((__gm__ uint8_t*)Y);
    extra.SetGlobalBuffer((__gm__ float*)Extra);
    params.SetGlobalBuffer((__gm__ float*)Params);
    z.SetGlobalBuffer((__gm__ float*)Z);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;

    pipe.InitBuffer(buf,(4*Pitch+4*c)*4+2*Bytes);
    auto mem=buf.Get<float>();
    auto ab=mem[4*Pitch];
    auto masks=ab[4*c].ReinterpretCast<uint8_t>();
    DataCopy(ab,params,4*c);
    fence<HardEvent::MTE2_V>();
    BinaryRepeatParams broad(1,1,0,8,8,0);

    uint32_t take=hw>=rows?rows:hw;
    uint16_t count=rows/take;
    uint32_t sections=hw/take;
    DataCopyExtParams io{count,take*32,(c-8)*hw*4,0,0};
    DataCopyExtParams save{count,take*32,0,(c-8)*hw*4,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.0f};
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    uint32_t turn=0;
    for(uint32_t t=GetBlockIdx();t<jobs;t+=GetBlockNum()){
        int id=turn++%2;
        auto a=mem[id*2*Pitch];
        auto d=a[Pitch];
        auto bits=masks[id*Bytes];
        uint32_t segment=t/(c/8);
        uint32_t ch=t*8-segment*c;
        uint32_t offset=(segment/sections)*count*c*hw+ch*hw+(segment%sections)*L;
        constexpr uint32_t n=L;
        constexpr uint8_t reps=L/64;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopyPad(a,x[offset],io,pad);
        if constexpr(Back||Skip)DataCopyPad(d,extra[offset],io,pad);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        Sub(a,a,ab[ch],64,reps,broad);
        if constexpr(Back){
            Sub(d,d,ab[c+ch],64,reps,broad);
            Mul(a,a,ab[2*c+ch],64,reps,broad);
            Sub(a,d,a,n);
            Mul(a,a,ab[3*c+ch],64,reps,broad);
        }else{
            Mul(a,a,ab[c+ch],64,reps,broad);
            Mul(a,a,ab[2*c+ch],64,reps,broad);
            Add(a,a,ab[3*c+ch],64,reps,broad);
            if constexpr(Skip)Add(a,a,d,n);
            if constexpr(!Raw) {
                Relu(a,a,n);
                Duplicate(a[L],0.f,128);
                CompareScalar(bits,a,0.f,CMPMODE::GT,Pitch);
            }
        }
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopyPad(z[offset],a,save);
        if constexpr(!Back&&!Raw)DataCopy(gates[t*Bytes],bits,Bytes);

        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
template<bool Back>
__global__ __aicore__ void bn8_finalize(GM_ADDR source,GM_ADDR state,GM_ADDR aux,
                                         GM_ADDR first,GM_ADDR second,GM_ADDR result,
                                         uint32_t c,uint32_t parts,float eps,float momentum) {
    constexpr uint32_t W=64;
    uint32_t ch=GetBlockIdx()*W;
    // The vector launcher may round the block count up to a hardware pair.
    if(ch>=c)return;
    GlobalTensor<float> x,w,b,rm,rv,out;
    x.SetGlobalBuffer((__gm__ float*)source);
    w.SetGlobalBuffer((__gm__ float*)state);
    b.SetGlobalBuffer((__gm__ float*)aux);
    rm.SetGlobalBuffer((__gm__ float*)first);
    rv.SetGlobalBuffer((__gm__ float*)second);
    out.SetGlobalBuffer((__gm__ float*)result);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,(2*parts+16)*W*4);
    auto m=buf.Get<float>();
    auto v=m[parts*W];
    auto q=m[2*parts*W];
    auto a=q[0],t=q[W],g=q[2*W],u=q[3*W];
    auto f=q[4*W],h=q[5*W],j=q[6*W],k=q[7*W];
    auto packed=q[8*W];
    DataCopyParams save{4,W/8,0,uint16_t((c-W)/8)};
    DataCopyParams stride{uint16_t(parts),uint16_t(W/8),uint16_t((c-W)/8),0};
    DataCopy(m,x[ch],stride);
    DataCopy(v,x[ch+c*parts],stride);
    DataCopy(a,w[ch],W);
    if constexpr(Back) {
        DataCopy(t,w[c+ch],W);
        DataCopy(g,w[2*c+ch],W);
    }else{
        DataCopy(t,b[ch],W);
        DataCopy(g,rm[ch],W);
        DataCopy(u,rv[ch],W);
    }
    fence<HardEvent::MTE2_V>();
    for(uint32_t n=parts/2;n>0;n=n/2) {
        Add(m,m,m[n*W],n*W);
        Add(v,v,v[n*W],n*W);
        PipeBarrier<PIPE_V>();
    }
    const float length=float(int32_t(parts*rows));
    const float factor=1.f/length;
    if constexpr(Back){
        Mul(v,v,t,W);
        Muls(f,m,factor,W);
        Mul(h,v,t,W);
        Mul(j,g,t,W);
        Muls(h,h,factor,W);
        PipeBarrier<PIPE_V>();
        Adds(packed,a,0.f,W);
        Adds(packed[W],f,0.f,W);
        Adds(packed[2*W],h,0.f,W);
        Adds(packed[3*W],j,0.f,W);
        fence<HardEvent::V_MTE3>();
        DataCopy(out[ch],packed,save);
        DataCopy(rm[ch],v,W);
        DataCopy(rv[ch],m,W);
    }else{
        Muls(m,m,factor,W);
        Muls(v,v,factor,W);
        Mul(f,m,m,W);
        Duplicate(k,1.f,W);
        Sub(v,v,f,W);
        Maxs(v,v,0.f,W);
        Adds(h,v,eps,W);
        Muls(v,v,length/(length-1.f),W);
        Sqrt(h,h,W);
        Sub(f,m,g,W);
        Sub(j,v,u,W);
        Muls(f,f,momentum,W);
        Muls(j,j,momentum,W);
        PipeBarrier<PIPE_V>();
        Div(packed[W],k,h,W);
        Add(g,g,f,W);
        Add(u,u,j,W);
        PipeBarrier<PIPE_V>();
        Adds(packed,m,0.f,W);
        Adds(packed[2*W],a,0.f,W);
        Adds(packed[3*W],t,0.f,W);
        fence<HardEvent::V_MTE3>();
        DataCopy(rm[ch],g,W);
        DataCopy(rv[ch],u,W);
        DataCopy(out[ch],packed,save);
    }
}
extern "C" void bn8(void* st,unsigned char* x,unsigned char* y,unsigned char* g,unsigned char* p,
                    unsigned char* z,unsigned char* dr,uint32_t n,uint32_t c,uint32_t hw,int mode,
                    float eps,float momentum) {
    if(n!=64 || c%64 || c<64 || c>2048 || (hw!=49 && hw!=196 && hw!=784 && hw!=3136))return;
    uint32_t pieces=n*hw/rows;
    uint32_t jobs=pieces*(c/8);
    if(mode==8){
        bn8_finalize<false><<<c/64,nullptr,st>>>(x,y,g,p,z,dr,c,pieces,eps,momentum);
        return;
    }
    if(mode==9){
        bn8_finalize<true><<<c/64,nullptr,st>>>(x,y,g,p,z,dr,c,pieces,0.f,0.f);
        return;
    }
    #define REDUCE(b) bn8_partial_pipe<b><<<48,nullptr,st>>>(x,y,g,p,z,dr,pieces,c,hw)
    #define APPLY(b,r) bn8_apply_pipe<b,r><<<48,nullptr,st>>>(x,y,g,p,z,c,hw,jobs)
    if(mode==0) REDUCE(false);
    if(mode==1) APPLY(false,false);
    if(mode==2) APPLY(false,true);
    if(mode==3) REDUCE(true);
    if(mode==5) APPLY(true,false);
    if(mode==6) bn8_apply_pipe<false,false,true><<<48,nullptr,st>>>(x,y,g,p,z,c,hw,jobs);
    if(mode==7) bn8_partial_pipe<true,true><<<48,nullptr,st>>>(x,y,g,p,z,dr,pieces,c,hw);
    #undef REDUCE
    #undef APPLY
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(
        _SOURCE,
        "bn8",
        [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 4 + [ctypes.c_float] * 2,
    )


def _launch(shape, mode, *values, eps=0.0, momentum=0.0):
    _build()(
        active_stream(),
        *(v.data_ptr() if v is not None else None for v in values),
        *shape,
        mode,
        eps,
        momentum,
    )


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip, weight, bias, layer, project):
        n, groups, h, w, lanes = x.shape
        c = groups * 8
        if (
            n != 64
            or h != w
            or h not in (7, 14, 28)
            or lanes != 8
            or c % 64
            or not 64 <= c <= 2048
            or x.dtype != torch.float32
            or x.device.type != "npu"
            or not x.is_contiguous()
            or (
                skip is not None
                and (
                    skip.shape != x.shape
                    or skip.device != x.device
                    or skip.dtype != x.dtype
                    or not skip.is_contiguous()
                )
            )
            or any(
                t.shape != (c,)
                or t.device != x.device
                or t.dtype != x.dtype
                or not t.is_contiguous()
                for t in (weight, bias, layer.running_mean, layer.running_var)
            )
        ):
            raise ValueError("Unsupported ResNet normalization tensor")
        shape = (n, c, h * w)
        parts = n * h * w // 784
        scratch = x.new_empty((2, parts, c))
        _launch(shape, 0, x, None, None, None, scratch, None)
        stats = x.new_empty(4 * c)
        layer.num_batches_tracked.add_(1)
        _launch(
            shape,
            8,
            scratch,
            weight,
            bias,
            layer.running_mean,
            layer.running_var,
            stats,
            eps=layer.eps,
            momentum=layer.momentum,
        )

        # Store one ReLU bit per lane with a 32-byte aligned row stride.
        mask = (
            None if project else x.new_empty((parts * groups, 800), dtype=torch.uint8)
        )
        out = torch.empty_like(x)
        _launch(
            shape,
            6 if project else (2 if skip is not None else 1),
            x,
            mask,
            skip,
            stats,
            out,
            None,
        )
        ctx.save_for_backward(x, mask, stats, weight)
        ctx.skip = skip is not None
        return out

    @staticmethod
    def backward(ctx, grad):
        x, mask, stats, _ = ctx.saved_tensors
        n, groups, h, w, lanes = x.shape
        c = groups * lanes
        shape = (n, c, h * w)
        with torch.npu.device(x.device):
            grad = grad.contiguous()
            scratch = x.new_empty((2, n * h * w // 784, c))
            dz = grad if mask is None else torch.empty_like(x)
            _launch(
                shape,
                7 if mask is None else 3,
                x,
                grad if mask is None else mask,
                grad,
                stats,
                scratch,
                dz,
            )
            dw, db = x.new_empty(c), x.new_empty(c)
            factors = torch.empty_like(stats)
            _launch(shape, 9, scratch, stats, None, dw, db, factors)
            dx = torch.empty_like(x)
            _launch(shape, 5, x, None, dz, factors, dx, None)
        return dx, dz if ctx.skip else None, dw, db, None, None


class _Projection(Packed):
    """Reuse C8 activations and compute dW with FP32, never DETR's HF32."""

    @staticmethod
    def backward(ctx, grad):
        x, weight, _ = ctx.saved_tensors
        g = grad.contiguous()
        if not all(ctx.needs_input_grad[:2]) or not _plain_grid(g):
            return Packed.backward(ctx, grad)
        with torch.npu.device(x.device):
            o, c = weight.shape[:2]
            transposed = packed_conv.training_filter(weight, transpose=True)
            dx = packed_conv._conv(g, transposed, None, (o, c, 1, 1, 0))
            dw = projection_gradient.weight_gradient(x, g, hf32=False).view_as(weight)
        return dx, dw, None, None


def _pair(x, conv, bn, skip=None, *, project=False):
    stride = conv.stride[0]
    if stride == 2 and conv.kernel_size == (1, 1):
        x = subsample_packed(x)
        stride = 1
    op = Packed
    if (
        conv.kernel_size == (1, 1)
        and stride == 1
        and conv.padding == (0, 0)
        and len(x) == 64
        and x.size(2) == x.size(3)
        and (conv.in_channels, conv.out_channels, x.size(2))
        in ((512, 256, 28), (1024, 256, 14), (256, 1024, 14))
        and _plain_grid(x)
        and projection_gradient.build_gradient(hf32=False) is not None
    ):
        op = _Projection
    y = op.apply(x, conv.weight, stride, conv.padding[0])
    return _Norm.apply(y, skip, bn.weight, bn.bias, bn, project)


def _apply_stage(x, layer):
    for block in layer:
        y = _pair(x, block.conv1, block.norm1)
        y = _pair(y, block.conv2, block.norm2)
        skip = (
            x if block.downsample is None else _pair(x, *block.downsample, project=True)
        )
        x = _pair(y, block.conv3, block.norm3, skip)
    return x


def _supported(net):
    if (
        type(net) is not ResNet
        or list(net.out_layers) != [4]
        or list(net.out_strides) != [32]
        or net.frozen_layers
        or any(net.segments)
        or getattr(net.forward, "__func__", None) is not ResNet.forward
        or tuple(len(m) for m in (net.layer1, net.layer2, net.layer3, net.layer4))
        != (3, 4, 6, 3)
    ):
        return False
    for layer in (net.layer3, net.layer4):
        if type(layer) is not nn.Sequential:
            return False
        for index, b in enumerate(layer):
            if (
                type(b) is not Bottleneck
                or b.drop_path is not None
                or type(b.relu) is not nn.ReLU
                or b.stride != (2 if index == 0 else 1)
                or (index == 0) != (b.downsample is not None)
            ):
                return False
            pairs = [
                (b.conv1, b.norm1, 1),
                (b.conv2, b.norm2, 3),
                (b.conv3, b.norm3, 1),
            ]
            if b.downsample is not None:
                if type(b.downsample) is not nn.Sequential or len(b.downsample) != 2:
                    return False
                pairs.append((*b.downsample, 1))
            for conv, bn, k in pairs:
                if (
                    type(conv) is not nn.Conv2d
                    or conv.bias is not None
                    or conv.groups != 1
                    or conv.dilation != (1, 1)
                    or conv.padding_mode != "zeros"
                    or conv.kernel_size != (k, k)
                    or conv.stride not in ((1, 1), (2, 2))
                    or conv.padding != (k // 2, k // 2)
                    or conv.in_channels % 64
                    or conv.out_channels % 64
                    or conv.out_channels > 2048
                    or type(bn) is not nn.BatchNorm2d
                    or not bn.affine
                    or not bn.track_running_stats
                    or bn.momentum is None
                ):
                    return False
    return True


def _features(net, input):
    x = input["image"]
    if (
        not net.training
        or x.device.type != "npu"
        or x.shape != (64, 3, 224, 224)
        or x.dtype != torch.float32
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or torch.npu.conv.allow_hf32
        or torch.npu.matmul.allow_hf32
        or not _plain_grid(x)
        or any(
            not m.training
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            for stage in (net.layer3, net.layer4)
            for m in stage.modules()
        )
    ):
        return ResNet.forward(net, input)
    # Select the route before any running statistics change. A failure after
    # this point cannot replay the batch without changing the running means.
    with torch.npu.device(x.device):
        x = net.layer2(net.layer1(net.layer0(x)))
        y = _apply_stage(pack(x), net.layer3)
        z = _apply_stage(y, net.layer4)
        return {"features": [unpack(z)], "strides": net.get_outstrides()}


def optimize_final_stages(net):
    if _supported(net) and all(
        build() is not None for build in (build_conv, build_cube, _build)
    ):
        projection_gradient.build_gradient(hf32=False)
        net.forward = partial(_features, net)
