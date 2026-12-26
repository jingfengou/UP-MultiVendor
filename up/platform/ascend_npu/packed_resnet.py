"""Run the fused ResNet50 classification backbone in the native CANN layout."""

import ctypes
from functools import lru_cache

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck
from up.utils.general.log_helper import default_logger as logger

from .compiler import active_stream, compile_kernel
from .packed_conv import bake, build_conv

_LAYOUT = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E>
__aicore__ inline void fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
}
template<bool rgb>
__global__ __aicore__ void res_layout(GM_ADDR X,GM_ADDR LUT,GM_ADDR Y){
    // The classifier takes 224-square RGB and returns 2048 planes of 7x7.
    constexpr unsigned pixels=224*224,T=896,L=rgb?T*8:16*49*8;
    constexpr unsigned NT=rgb?8*pixels/T:8*256/16;
    GlobalTensor<float> x,y;
    GlobalTensor<uint32_t> index;
    x.SetGlobalBuffer((__gm__ float*)X);
    y.SetGlobalBuffer((__gm__ float*)Y);
    index.SetGlobalBuffer((__gm__ uint32_t*)LUT);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,L*3*4);
    auto a=buf.Get<float>();auto b=a[L];auto ix=buf.Get<uint32_t>()[2*L];
    DataCopy(ix,index,L);
    if constexpr(rgb)Duplicate(a[T*3],0.f,8);
    for(unsigned t=GetBlockIdx();t<NT;t+=GetBlockNum()) {
        if constexpr(rgb) {
           unsigned base=(t/(pixels/T))*3*pixels+t%(pixels/T)*T;
           DataCopyParams cp{3,T/8,(pixels-T)/8,0};
           DataCopy(a,x[base],cp);
        } else {
           DataCopy(a,x[t*L],L);
        }
        fence<HardEvent::MTE2_V>();
        Gather(b,a,ix,0,L);
        fence<HardEvent::V_MTE3>();
        DataCopy(y[t*L],b,L);
        fence<HardEvent::MTE3_V>();
        fence<HardEvent::V_MTE2>();
    }
}
extern "C" void convert_image(void* stream,unsigned char*x,unsigned char*idx,unsigned char*y,int rgb) {
    if(rgb) res_layout<true><<<48,nullptr,stream>>>(x,idx,y);
    else res_layout<false><<<48,nullptr,stream>>>(x,idx,y);
}
"""


def _layout(device):
    convert = compile_kernel(
        _LAYOUT, "convert_image", [ctypes.c_void_p] * 4 + [ctypes.c_int]
    )
    if not convert:
        return None
    # Gather uses byte offsets. RGB lanes 3..7 point at the shared zero.
    i = torch.arange(896 * 8, device="cpu")
    rgb = (4 * torch.where(i % 8 < 3, i % 8 * 896 + i // 8, 3 * 896)).to(
        device=device, dtype=torch.int32
    )
    positions = torch.arange(16 * 49 * 8, device="cpu").view(16, 49, 8)
    final = (positions.transpose(1, 2).contiguous().flatten() * 4).to(
        device=device, dtype=torch.int32
    )

    def reorder(x, image):
        if image:
            index, shape = rgb, (8, 1, 224, 224, 8)
        else:
            index, shape = final, (8, 2048, 7, 7)
        y = x.new_empty(shape)
        convert(
            active_stream(), x.data_ptr(), index.data_ptr(), y.data_ptr(), int(image)
        )
        return y

    return reorder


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
def build_residual():
    return compile_kernel(
        _ADD_RELU, "add_relu", [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
    )


@lru_cache(maxsize=1)
def _kernels():
    add = build_residual()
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
    reorder = _layout(net.layer0[0].weight.device)
    if reorder is None:
        return fallback
    blocks = []
    try:
        stem = bake(net.layer0[0])
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for b in layer:
                proj = bake(b.downsample[0]) if b.downsample is not None else None
                blocks.append(
                    (
                        bake(b.conv1, relu=True),
                        bake(b.conv2, relu=True),
                        bake(b.conv3),
                        proj,
                    )
                )
    except ValueError:
        return fallback

    disabled = False

    def features(image):
        nonlocal disabled
        import torch_npu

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
            or not image.is_contiguous()
            or torch_npu.get_npu_format(image) not in (0, 2)
        ):
            return fallback(image)
        try:
            with torch.npu.device(image.device):
                first = stem(reorder(image, True))
                if first.shape != (8, 8, 112, 112, 8):
                    raise ValueError("Unexpected stem shape")
                z = image.new_empty((len(image), 8, 56, 56, 8))
                pool(active_stream(), first.data_ptr(), z.data_ptr(), len(image) * 8)
                for a, b, c, proj in blocks:
                    skip = z if proj is None else proj(z)
                    value = c(b(a(z)))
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
                if z.shape != (8, 256, 7, 7, 8):
                    raise ValueError("Unexpected classifier output shape")
                return reorder(z, False)
        except (RuntimeError, ValueError) as error:
            disabled = True
            logger.warning(
                "Packed ResNet50 unavailable, using standard convolutions: %s", error
            )
            return fallback(image)

    return features
