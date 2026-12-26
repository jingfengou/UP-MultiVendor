"""Residual forward and backward for the 910B2C ResNet50 classifier."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck

from .compiler import active_stream, compile_kernel

_RESIDUAL = r"""
#include "kernel_operator.h"
using namespace AscendC;

template<int TILE,bool Back>
__global__ __aicore__ void residual_relu(GM_ADDR first, GM_ADDR other, GM_ADDR gate, GM_ADDR out, uint32_t count) {
    GlobalTensor<float> x,y,z,g;
    g.SetGlobalBuffer((__gm__ float*)gate,count);
    x.SetGlobalBuffer((__gm__ float*)first,count);
    y.SetGlobalBuffer((__gm__ float*)other,count);
    z.SetGlobalBuffer((__gm__ float*)out,count);
    TPipe pipe;
    TQue<QuePosition::VECIN,2> xq,yq,gq;
    TBuf<TPosition::VECCALC> buf;
    TQue<QuePosition::VECOUT,2> zq;
    pipe.InitBuffer(xq,2,TILE*sizeof(float));
    pipe.InitBuffer(yq,2,TILE*sizeof(float));
    pipe.InitBuffer(zq,2,TILE*sizeof(float));
    if constexpr(Back){
        pipe.InitBuffer(gq,2,TILE*sizeof(float));
        pipe.InitBuffer(buf,TILE*4+TILE/8);
    }
    for (uint32_t off=GetBlockIdx()*TILE;off<count;off+=TILE*GetBlockNum()) {
        uint32_t n=count-off;
        if(n>TILE)n=TILE;
        auto a=xq.AllocTensor<float>();
        auto b=yq.AllocTensor<float>();
        DataCopy(a,x[off],n);
        DataCopy(b,y[off],n);
        if constexpr(Back) {
            auto temp=gq.AllocTensor<float>();
            DataCopy(temp,g[off],n);
            gq.EnQue(temp);
        }
        xq.EnQue(a);
        yq.EnQue(b);
        auto u=xq.DeQue<float>();
        auto v=yq.DeQue<float>();
        auto w=zq.AllocTensor<float>();
        if constexpr(Back){
            auto saved=gq.DeQue<float>();
            auto tmp=buf.Get<float>();
            auto bits=tmp[TILE].ReinterpretCast<uint8_t>();
            const unsigned len=(n+255U)/256U*256U;
            CompareScalar(bits,saved,0.0f,CMPMODE::GT,len);
            Add(tmp,u,v,n);
            Select(w,bits,tmp,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,len);
            gq.FreeTensor(saved);
        }else{
            Add(w,u,v,n);
            Relu(w,w,n);
        }
        zq.EnQue(w);
        xq.FreeTensor(u);
        yq.FreeTensor(v);
        auto r=zq.DeQue<float>();
        DataCopy(z[off],r,n);
        zq.FreeTensor(r);
    }
}
extern "C" void residual(void* st,unsigned char* x,unsigned char* y,unsigned char* gate,
                     unsigned char* z,uint32_t n){
    constexpr int width=4096;
    int blocks=(n+width-1)/width;
    if(blocks>48)blocks=48;
    if (gate) residual_relu<width,true><<<blocks,nullptr,st>>>(x,y,gate,z,n);
    else residual_relu<width,false><<<blocks,nullptr,st>>>(x,y,gate,z,n);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _RESIDUAL, "residual", [ctypes.c_void_p] * 5 + [ctypes.c_uint32]
    )


def _combine(x, y, gate=None):
    import torch_npu

    x, y = x.contiguous(), y.contiguous()
    inputs = (x, y) if gate is None else (x, y, gate)
    if (
        not 0 < x.numel() < 2**31
        or x.numel() % 8
        or any(
            a.shape != x.shape
            or a.device != x.device
            or a.dtype != torch.float32
            or not a.is_contiguous()
            or torch_npu.get_npu_format(a) not in (0, 2)
            for a in inputs
        )
    ):
        return (
            torch.relu(x + y)
            if gate is None
            else torch.ops.aten.threshold_backward(x + y, gate, 0)
        )
    z = torch.empty_like(x)
    with torch.npu.device(x.device):
        _kernel()(
            active_stream(),
            x.data_ptr(),
            y.data_ptr(),
            gate.data_ptr() if gate is not None else None,
            z.data_ptr(),
            x.numel(),
        )
    return z


class _Fork(torch.autograd.Function):
    """Combine both incoming gradients in registers before applying the ReLU mask."""

    @staticmethod
    def forward(ctx, x, skip):
        y = _combine(x, skip)
        ctx.save_for_backward(y)
        return y, y.view_as(y)

    @staticmethod
    def backward(ctx, first, second):
        (y,) = ctx.saved_tensors
        grad = _combine(first, second, y)
        return grad, grad


class _Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip):
        y = _combine(x, skip)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        d = torch.ops.aten.threshold_backward(grad, y, 0)
        return d, d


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
        if i + 1 == len(blocks):
            return _Residual.apply(y, skip)
        x, skip = _Fork.apply(y, skip)


def _projection(conv, x):
    if (
        conv.training
        and x.device.type == "npu"
        and torch.is_grad_enabled()
        and x.ndim == 4
        and x.shape[2:] == (56, 56)
        and x.dtype == conv.weight.dtype == torch.float32
        and not torch.is_autocast_enabled("npu")
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.npu.conv.allow_hf32
        and not torch.npu.matmul.allow_hf32
    ):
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
