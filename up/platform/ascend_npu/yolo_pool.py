"""Compose separable 5x5 max-pooling masks for 910B2C in 16-channel storage."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.plugins.yolo26.models.blocks import SPPF

from .compiler import active_stream, compile_kernel
from .yolo_channels import _blocked, _training

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
// One bit per channel. For 20x20 the first 400 uint16 words in
// each plane are densely packed. The spare storage comes after all
// planes. Shift the horizontal winner row by the vertical offset.
// Retaining both winner masks preserves the native tie order.
__global__ __aicore__ void pool_bits(GM_ADDR H,GM_ADDR V,GM_ADDR Y,unsigned count){
    constexpr unsigned P=400,B=5*P,Z=5*B,Words=2*Z+B;
    GlobalTensor<uint16_t> h,v,y;
    h.SetGlobalBuffer((__gm__ uint16_t*)H);
    v.SetGlobalBuffer((__gm__ uint16_t*)V);
    y.SetGlobalBuffer((__gm__ uint16_t*)Y);
    TPipe p;
    TBuf<TPosition::VECCALC> data;
    p.InitBuffer(data,Words*2*sizeof(uint16_t));
    auto mem=data.Get<uint16_t>();
    Duplicate(mem,(uint16_t)0,Words*2);
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    int turn=0;
    for(unsigned i=GetBlockIdx();i<count;i+=GetBlockNum()){
        int id=turn++&1;
        auto a=mem[Words*id],b=a[Z],o=b[B];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(b,v[i*B],B);
        for(int r=0;r<5;++r){
            unsigned skip=r>2?(r-2)*20:0;
            unsigned shift=r<2?(2-r)*20:0;
            unsigned need=400-skip-shift;
            unsigned prefix=shift%16;
            unsigned stride=(P-((prefix+need+15)/16)*16)/16;
            DataCopyExtParams in{5,need*2,(P-need)*2,stride,0};
            DataCopyPadExtParams<uint16_t> pad{true,(uint8_t)prefix,0,0};
            DataCopyPad(a[r*B+shift-prefix],h[i*B+skip],in,pad);
        }
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        for(int r=0;r<5;++r){
            for(int c=0;c<5;++c)And(o[r*B+c*P],a[r*B+c*P],b[r*P],P);
        }
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(y[i*Z],o,Z);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void compose_pool(void* stream,unsigned char* a,unsigned char* b,unsigned char* y,unsigned n){
    pool_bits<<<48,nullptr,stream>>>(a,b,y,n);
}
"""


@lru_cache(maxsize=1)
def build():
    return compile_kernel(
        _SOURCE, "compose_pool", [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
    )


def compose(row, col):
    if any(t.shape != (32, 256, 5, 26) or not _blocked(t) for t in (row, col)):
        return None
    dst = torch.ops.npu.empty_with_format(
        [32, 256, 25, 26], dtype=row.dtype, device=row.device, acl_format=3
    )
    if not _blocked(dst) or row.device != col.device:
        return None
    build()(
        active_stream(),
        row.data_ptr(),
        col.data_ptr(),
        dst.data_ptr(),
        32 * (256 // 16),
    )
    return dst


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        with torch.npu.device(x.device):
            y, a = F.max_pool2d(x, (1, 5), 1, (0, 2), return_indices=True)
            u, b = F.max_pool2d(y, (5, 1), 1, (2, 0), return_indices=True)
            idx = compose(a, b)
            if idx is None:
                u, idx = F.max_pool2d(x, 5, 1, 2, return_indices=True)
            ctx.save_for_backward(x, idx)
            return u

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, idx = ctx.saved_tensors
        return torch.ops.aten.max_pool2d_with_indices_backward.default(
            g, x, [5, 5], [1, 1], [2, 2], [1, 1], False, idx
        )


def _pool(layer, input):
    if (
        isinstance(input, torch.Tensor)
        and input.shape == (32, 256, 20, 20)
        and _training(layer)
        and _blocked(input)
        and layer.kernel_size == 5
        and layer.stride == layer.dilation == 1
        and layer.padding == 2
        and not layer.ceil_mode
        and not layer.return_indices
    ):
        return _Pool.apply(input)
    return nn.MaxPool2d.forward(layer, input)


def optimize_pool(network):
    import torch_npu

    # The saved winner mask is a private backend format, not an ATen index tensor.
    if (
        torch_npu.__version__.split("+")[0] != "2.7.1.post2"
        or torch.npu.get_device_name() != "Ascend910B2C"
    ):
        return
    for unit in network.modules():
        if (
            type(unit) is SPPF
            and type(unit.m) is nn.MaxPool2d
            and getattr(unit.m.forward, "__func__", None) is nn.MaxPool2d.forward
            and build() is not None
        ):
            unit.m.forward = partial(_pool, unit.m)
