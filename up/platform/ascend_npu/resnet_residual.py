"""Residual forward and backward for the 910B2C ResNet50 classifier."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck

from . import resnet_projection
from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_RESIDUAL = r"""
#include "kernel_operator.h"
using namespace AscendC;
// Mode 0 stores one bit per output; Mode 1 gates a sum; Mode 2 gates one gradient.
template<int Mode>
__global__ __aicore__ void fork_bit(GM_ADDR X,GM_ADDR Y,GM_ADDR Bits,GM_ADDR Out,uint32_t count){
    constexpr uint32_t K=7168;
    GlobalTensor<float> x,y,output;
    GlobalTensor<uint8_t> flags;
    x.SetGlobalBuffer((__gm__ float*)X,count);
    y.SetGlobalBuffer((__gm__ float*)Y,count);
    output.SetGlobalBuffer((__gm__ float*)Out,count);
    flags.SetGlobalBuffer((__gm__ uint8_t*)Bits,count/8);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena,6*K*4+K/4);
    auto buf=arena.Get<float>();
    auto bits=buf[6*K].ReinterpretCast<uint8_t>();
    for(unsigned i=0;i<2;i++)SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned turn=0;
    for(unsigned off=GetBlockIdx()*K;off<count;off+=K*GetBlockNum()){
        auto n=count-off;
        if(n>K)n=K;
        unsigned id=turn++&1;
        auto a=buf[id*3*K],b=a[K],z=b[K];
        auto mask=bits[id*(K/8)];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(a,x[off],n);
        if constexpr(Mode!=2)DataCopy(b,y[off],n);
        if constexpr(Mode!=0)DataCopy(mask,flags[off/8],n/8);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        if constexpr(Mode!=2)Add(a,a,b,n);
        if constexpr(Mode==0){
            Relu(z,a,n);
            CompareScalar(mask,a,0.f,CMPMODE::GT,n);
        }else{
            Select(z,mask,a,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,n);
        }
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(output[off],z,n);
        if constexpr(Mode==0)DataCopy(flags[off/8],mask,n/8);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(unsigned i=0;i<2;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void forkbn(void* stream,unsigned char* x,unsigned char*y,unsigned char* gate,unsigned char* z,unsigned count,unsigned mode){
    if(!count||count%256||count>0x40000000u)return;
    if(!mode)fork_bit<0><<<48,nullptr,stream>>>(x,y,gate,z,count);
    else if(mode==1)fork_bit<1><<<48,nullptr,stream>>>(x,y,gate,z,count);
    else fork_bit<2><<<48,nullptr,stream>>>(x,y,gate,z,count);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _RESIDUAL, "forkbn", [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 2
    )


def _plain(x):
    x = x.contiguous()
    if not _plain_grid(x):
        x = torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)
    return x


def _apply(x, y, mask=None):
    x = _plain(x)
    mode = 0 if mask is None else 1 if y is not None else 2
    if mask is None:
        mask = x.new_empty((x.numel() // 8,), dtype=torch.uint8)
    y = x if y is None else _plain(y)
    z = torch.empty_like(x)
    if not all(_plain_grid(t) for t in (x, y, z, mask)):
        raise ValueError("Expected unpadded tensors for the residual gate")
    with torch.npu.device(x.device):
        _kernel()(
            active_stream(),
            x.data_ptr(),
            y.data_ptr(),
            mask.data_ptr(),
            z.data_ptr(),
            x.numel(),
            mode,
        )
    return z, mask


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip, pair):
        out, mask = _apply(x, skip)
        ctx.save_for_backward(mask)
        return (out, out.view_as(out)) if pair else out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, first, second=None):
        (mask,) = ctx.saved_tensors
        grad, _ = _apply(first, second, mask)
        return grad, grad, None


def _residual(x, skip, pair):
    # CANN reads a 32-byte aligned bit mask. Other layouts keep native autograd.
    if (
        x.shape == skip.shape
        and x.device == skip.device
        and x.device.type == "npu"
        and x.dtype == skip.dtype == torch.float32
        and x.shape in ((64, 256, 56, 56), (64, 512, 28, 28))
        and _plain_grid(x)
        and _plain_grid(skip)
    ):
        return _Gate.apply(x, skip, pair)
    out = torch.relu(x + skip)
    return (out, out) if pair else out


def _stage(blocks, x):
    if (
        not blocks.training
        or x.device.type != "npu"
        or not torch.is_grad_enabled()
        or x.dtype != torch.float32
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
        or any(b._forward_hooks or b._forward_pre_hooks for b in blocks)
    ):
        return nn.Sequential.forward(blocks, x)
    skip = x
    for i, b in enumerate(blocks):
        y = b.relu(b.norm1(b.conv1(x)))
        y = b.relu(b.norm2(b.conv2(y)))
        y = b.norm3(b.conv3(y))
        if b.downsample is not None:
            skip = b.downsample(skip)
        pair = i + 1 != len(blocks)
        out = _residual(y, skip, pair)
        if not pair:
            return out
        x, skip = out


def _projection(conv, x):
    if (
        conv.training
        and x.device.type == "npu"
        and torch.is_grad_enabled()
        and x.ndim == 4
        and x.shape[2:] in ((56, 56), (28, 28))
        and x.dtype == conv.weight.dtype == torch.float32
        and not torch.is_autocast_enabled("npu")
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.npu.conv.allow_hf32
        and not torch.npu.matmul.allow_hf32
    ):
        projected = resnet_projection.project(x, conv.weight)
        if projected is not None:
            return projected
        if x.size(2) != 56:
            return nn.Conv2d.forward(conv, x)
        weight = conv.weight.flatten(1)
        return torch.bmm(weight.expand(x.size(0), -1, -1), x.flatten(2)).unflatten(
            2, (56, 56)
        )
    return nn.Conv2d.forward(conv, x)


def optimize_residuals(trunk):
    layers = (trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)
    if (
        any(type(layer) is not nn.Sequential for layer in layers)
        or tuple(map(len, layers)) != (3, 4, 6, 3)
        or any(
            type(b) is not Bottleneck
            or type(b.relu) is not nn.ReLU
            or b.drop_path is not None
            for layer in layers
            for b in layer
        )
        or _kernel() is None
    ):
        return
    resnet_projection.build()
    for layer in layers:
        layer.forward = partial(_stage, layer)
        for m in layer.modules():
            if (
                type(m) is nn.Conv2d
                and m.kernel_size == m.stride == m.dilation == (1, 1)
                and m.padding == (0, 0)
                and m.bias is None
                and m.groups == 1
            ):
                m.forward = partial(_projection, m)
