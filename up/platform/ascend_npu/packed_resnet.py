"""Run the fused ResNet50 classification backbone in the native CANN layout."""

import ctypes
from functools import lru_cache

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck
from up.utils.general.log_helper import default_logger as logger

from .compiler import active_stream, compile_kernel
from .packed_conv import bake, build_conv, pack, unpack

_ADD_RELU = r"""
#include "kernel_operator.h"
using namespace AscendC;
__global__ __aicore__ void residual_relu(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst, uint32_t count) {
    constexpr uint32_t tile = 4096;
    GlobalTensor<float> x, y, out;
    x.SetGlobalBuffer((__gm__ float*)lhs);
    y.SetGlobalBuffer((__gm__ float*)rhs);
    out.SetGlobalBuffer((__gm__ float*)dst);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qx, qy;
    TQue<QuePosition::VECOUT, 2> qz;
    pipe.InitBuffer(qx, 2, tile * sizeof(float));
    pipe.InitBuffer(qy, 2, tile * sizeof(float));
    pipe.InitBuffer(qz, 2, tile * sizeof(float));
    for (uint32_t off = GetBlockIdx()*tile; off < count; off += tile*GetBlockNum()) {
        const uint32_t n = count - off < tile ? count - off : tile;
        auto a = qx.AllocTensor<float>();
        auto b = qy.AllocTensor<float>();
        DataCopy(a, x[off], n);
        DataCopy(b, y[off], n);
        qx.EnQue(a);
        qy.EnQue(b);
        auto u = qx.DeQue<float>();
        auto v = qy.DeQue<float>();
        auto z = qz.AllocTensor<float>();
        Add(z, u, v, n);
        Relu(z, z, n);
        qz.EnQue(z);
        qx.FreeTensor(u);
        qy.FreeTensor(v);
        auto saved = qz.DeQue<float>();
        DataCopy(out[off], saved, n);
        qz.FreeTensor(saved);
    }
}
extern "C" void add_relu(void* stream, unsigned char* x, unsigned char* y,
                         unsigned char* out, uint32_t count) {
    uint32_t blocks = (count + 4095)/4096;
    if (blocks > 48) blocks = 48;
    residual_relu<<<blocks,nullptr,stream>>>(x,y,out,count);
}
"""

_STEM = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {constexpr int T=7,H=112,In=114*8,Out=56*8;
template<HardEvent E>
__aicore__ inline void fence(){ SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0); }}
// One task produces seven rows in one eight-channel group. The first
// stripe includes the pool's upper zero padding. ReLU commutes with max.
__global__ __aicore__ void r50_stem_relu_pool(GM_ADDR X,GM_ADDR Y,unsigned tasks){
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer((__gm__ float*)X);
    dst.SetGlobalBuffer((__gm__ float*)Y);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,((2*T+1)*(In+Out)+T*Out)*4);
    auto a=buf.Get<float>();
    auto b=a[(2*T+1)*In];
    auto out=b[(2*T+1)*Out];
    BinaryRepeatParams get(1,2,2,8,16,16);
    BinaryRepeatParams tail(1,1,2,8,8,16);
    for(int tile=GetBlockIdx();tile<tasks;tile+=GetBlockNum()){
        bool top=(tile%8)==0;
        Duplicate(a,0.f,(2*T+1)*In);
        fence<HardEvent::V_MTE2>();
        uint16_t count=top?2*T:2*T+1;
        DataCopyParams rd{count,H,0,2};
        DataCopy(a[top*In+8],src[(tile*2*T-1+top)*H*8],rd);
        fence<HardEvent::MTE2_V>();
        for(int j=0;j<2*T+1;++j){
            Max(b[j*Out],a[j*In],a[j*In+8],64,7,get);
            Max(b[j*Out],b[j*Out],a[j*In+16],64,7,tail);
        }
        for(int j=0;j<T;++j){
            Max(out[j*Out],b[j*2*Out],b[(j*2+1)*Out],Out);
            Max(out[j*Out],out[j*Out],b[(j*2+2)*Out],Out);
        }
        Relu(out,out,T*Out);
        fence<HardEvent::V_MTE3>();
        DataCopy(dst[tile*T*Out],out,T*Out);
        fence<HardEvent::MTE3_V>();
    }
}
extern "C" void r50_stem(void* stream,unsigned char* x,unsigned char*y,unsigned groups) {
   r50_stem_relu_pool<<<48,nullptr,stream>>>(x,y,groups*8);
}
"""


@lru_cache(maxsize=1)
def _kernels():
    add = compile_kernel(
        _ADD_RELU, "add_relu", [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
    )
    pool = compile_kernel(_STEM, "r50_stem", [ctypes.c_void_p] * 3 + [ctypes.c_uint32])
    return add, pool


def _supported(net):
    if tuple(len(getattr(net, f"layer{i}")) for i in range(1, 5)) != (3, 4, 6, 3):
        return False
    if len(net.layer0) != 4 or net.training or torch.npu.conv.allow_hf32:
        return False
    first, norm, relu, pool = net.layer0
    if not (
        type(first) is nn.Conv2d
        and first.weight.shape == (64, 3, 7, 7)
        and first.stride == (2, 2)
        and type(norm) is nn.Identity
        and type(relu) is nn.ReLU
        and type(pool) is nn.MaxPool2d
        and (
            pool.kernel_size,
            pool.stride,
            pool.padding,
            pool.dilation,
            pool.ceil_mode,
            pool.return_indices,
        )
        == (3, 2, 1, 1, False, False)
    ):
        return False
    for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
        for unit in layer:
            if (
                type(unit) is not Bottleneck
                or unit.drop_path is not None
                or not all(
                    type(n) is nn.Identity for n in (unit.norm1, unit.norm2, unit.norm3)
                )
            ):
                return False
            if unit.downsample is not None and (
                len(unit.downsample) != 2 or type(unit.downsample[1]) is not nn.Identity
            ):
                return False
    return True


@torch.no_grad()
def prepare_classifier(net, fallback):
    if not _supported(net) or build_conv() is None:
        return fallback
    add, pool = _kernels()
    if not add or not pool:
        return fallback
    blocks = []
    try:
        stem = bake(net.layer0[0])
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for b in layer:
                proj = bake(b.downsample[0]) if b.downsample is not None else None
                blocks.append((bake(b.conv1), bake(b.conv2), bake(b.conv3), proj))
    except ValueError:
        return fallback

    disabled = False

    def features(image):
        nonlocal disabled
        if (
            disabled
            or net.training
            or torch.is_grad_enabled()
            or image.device.type != "npu"
            or image.dtype != torch.float32
            or image.shape != (8, 3, 224, 224)
            or torch.npu.conv.allow_hf32
            or torch.is_autocast_enabled("npu")
            or image.device != net.layer0[0].weight.device
        ):
            return fallback(image)
        try:
            with torch.npu.device(image.device):
                first = stem(pack(image))
                z = image.new_empty((len(image), 8, 56, 56, 8))
                pool(active_stream(), first.data_ptr(), z.data_ptr(), len(image) * 8)
                for a, b, c, proj in blocks:
                    skip = z if proj is None else proj(z)
                    value = c(torch.relu_(b(torch.relu_(a(z)))))
                    if value.shape != skip.shape:
                        raise RuntimeError("Unexpected residual shape")
                    z = torch.empty_like(value)
                    add(
                        active_stream(),
                        value.data_ptr(),
                        skip.data_ptr(),
                        z.data_ptr(),
                        z.numel(),
                    )
                return unpack(z)
        except (RuntimeError, ValueError) as error:
            disabled = True
            logger.warning(
                "Packed ResNet50 unavailable, using standard convolutions: %s", error
            )
            return fallback(image)

    return features
