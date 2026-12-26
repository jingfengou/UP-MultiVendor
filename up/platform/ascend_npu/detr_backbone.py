"""DETR's C8 training path. Keep frozen affine transforms after each convolution."""

import ctypes
from collections import OrderedDict
from functools import lru_cache, partial

import torch
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter

from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.utils.general.log_helper import default_logger as logger

from .compiler import active_stream, compile_kernel
from .cube_conv import build_cube
from .detr_projection import Projection, build_gradient
from .detr_stem import stem
from .packed_conv import build_conv, pack, unpack
from .subsample import subsample_packed

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace { constexpr unsigned width=6144; }
template<bool Back, bool Residual, bool Active, bool Join=false>
__global__ __aicore__ void frozen_c8(GM_ADDR X,GM_ADDR AB,GM_ADDR R,GM_ADDR Y,GM_ADDR DR,GM_ADDR Other,
        unsigned c,unsigned area,unsigned jobs){
    GlobalTensor<float> x,scale,r,y,dr,additional;
    if constexpr(Join)additional.SetGlobalBuffer((__gm__ float*)Other);
    x.SetGlobalBuffer((__gm__ float*)X);
    scale.SetGlobalBuffer((__gm__ float*)AB);
    r.SetGlobalBuffer((__gm__ float*)R);
    y.SetGlobalBuffer((__gm__ float*)Y);
    dr.SetGlobalBuffer((__gm__ float*)DR);
    // One activation bit per spatial lane, with 32-byte aligned transfers.
    GlobalTensor<uint8_t> mask;
    mask.SetGlobalBuffer((__gm__ uint8_t*)(Back ? R : DR));
    TPipe p;
    TBuf<TPosition::VECCALC> storage;
    p.InitBuffer(storage,(6*width+2*c)*4+(Join?width/4:0));
    auto v=storage.Get<float>();
    auto ab=v[6*width];

    DataCopy(ab,scale,2*c);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    BinaryRepeatParams broad(1,1,0,8,8,0);
    for(int i=0;i<2;i++)SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned tiles=(area*8+width-1)/width;
    unsigned turn=0;
    for(unsigned t=GetBlockIdx();t<jobs;t+=GetBlockNum()){
        int id=turn++%2;
        unsigned group=t/tiles;
        unsigned ch=(group*8)%c;
        unsigned col=(t%tiles)*width;
        unsigned off=group*area*8+col;
        unsigned count=area*8-col;
        if(count>width)count=width;
        unsigned reps=(count+63)/64;
        auto a=v[3*width*id];
        auto b=a[width];
        auto tmp=b[width];
        auto bits=(Back?b:tmp).ReinterpretCast<uint8_t>();
        if constexpr(Join)bits=ab[2*c].ReinterpretCast<uint8_t>()[id*(width/8)];
        uint32_t pad=(count+255)/256*256;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopy(a,x[off],count);
        if constexpr(Join)DataCopy(b,additional[off],count);
        if constexpr(!Back&&Residual)DataCopy(b,r[off],count);
        if constexpr(Back&&Active)DataCopy(bits,mask[t*(width/8)],pad/8);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        if constexpr(Back&&Active){
            if constexpr(Join)Add(a,a,b,count);
            if(pad>count)Duplicate(a[count],0.f,pad-count);
            Select(tmp,bits,a,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,pad);
            Mul(a,tmp,ab[ch],64,reps,broad);
        }else{
            Mul(a,a,ab[ch],64,reps,broad);
            if constexpr(!Back)Add(a,a,ab[c+ch],64,reps,broad);
            if constexpr(Residual)Add(a,a,b,count);
            if constexpr(Active){
                Relu(a,a,count);
                if(pad>count)Duplicate(a[count],0.f,pad-count);
                CompareScalar(bits,a,0.f,CMPMODE::GT,pad);
            }
        }
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(y[off],a,count);
        if constexpr(Back&&Residual)DataCopy(dr[off],tmp,count);
        if constexpr(!Back&&Active)DataCopy(mask[t*(width/8)],bits,pad/8);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void freeze8(void* st,unsigned char* x,unsigned char* a,unsigned char* r,
         unsigned char* y,unsigned char* dr,unsigned char* other,unsigned n,unsigned c,unsigned h,unsigned mode) {
    unsigned jobs=n*(c/8)*((h*8+width-1)/width);
    unsigned blocks=jobs<48?jobs:48;
#define GO(b,s,f) frozen_c8<b,s,f><<<blocks,nullptr,st>>>(x,a,r,y,dr,other,c,h,jobs)
    switch(mode){
        case 0:GO(false,false,true);break;
        case 1:GO(false,true,true);break;
        case 2:GO(true,false,true);break;
        case 3:
            if(other)frozen_c8<true,true,true,true><<<blocks,nullptr,st>>>(x,a,r,y,dr,other,c,h,jobs);
            else {GO(true,true,true);}
            break;
        case 4:GO(false,false,false);break;
        case 5:GO(true,false,false);break;
    }
}

"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _SOURCE, "freeze8", [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 4
    )


def _apply(x, coeff, extra, mode, second=None):
    n, groups, h, w, lanes = x.shape
    # Each 6144-element tile writes at most 768 bytes. The final tile
    # consumes only the aligned prefix, including when the width is odd.
    mask_shape = (n * groups * ((h * w + 767) // 768), 768)
    backward = mode in (2, 3)
    if (
        (
            second is not None
            and (
                mode != 3
                or second.shape != x.shape
                or second.device != x.device
                or second.dtype != x.dtype
                or not second.is_contiguous()
            )
        )
        or lanes != 8
        or ((mode in (1, 2, 3)) != (extra is not None))
        or not 0 < groups <= 256
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or not 0 < x.numel() < 2**31
        or coeff.shape != (groups * 16,)
        or not coeff.is_contiguous()
        or coeff.dtype != x.dtype
        or coeff.device != x.device
        or (
            extra is not None
            and (
                extra.shape != (mask_shape if backward else x.shape)
                or extra.dtype != (torch.uint8 if backward else x.dtype)
                or extra.device != x.device
                or not extra.is_contiguous()
            )
        )
    ):
        raise ValueError("Unsupported affine transform layout")
    result = torch.empty_like(x)
    aux = None
    if mode in (0, 1):
        aux = x.new_empty(mask_shape, dtype=torch.uint8)
    elif mode == 3:
        aux = torch.empty_like(x)
    with torch.npu.device(x.device):
        _kernel()(
            active_stream(),
            x.data_ptr(),
            coeff.data_ptr(),
            extra.data_ptr() if extra is not None else None,
            result.data_ptr(),
            aux.data_ptr() if aux is not None else None,
            second.data_ptr() if second is not None else None,
            n,
            groups * 8,
            h * w,
            mode,
        )
    return result, aux


class _Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff, skip, projection):
        # A downsample is affine only. The main branch adds its skip before ReLU.
        mode = 4 if projection else int(skip is not None)
        result, mask = _apply(x, coeff, skip, mode)
        ctx.save_for_backward(mask, coeff)
        ctx.backward_mode = 5 if projection else mode + 2
        return result

    @staticmethod
    def backward(ctx, grad):
        mask, coeff = ctx.saved_tensors
        dx, ds = _apply(grad.contiguous(), coeff, mask, ctx.backward_mode)
        return dx, None, ds, None


class _Fork(torch.autograd.Function):
    """Add the two incoming gradients before applying the ReLU gate and scale."""

    @staticmethod
    def forward(ctx, x, coeff, skip):
        output, mask = _apply(x, coeff, skip, 1)
        ctx.save_for_backward(mask, coeff)
        return output, output.view_as(output)

    @staticmethod
    def backward(ctx, grad, residual):
        mask, coeff = ctx.saved_tensors
        dx, ds = _apply(grad.contiguous(), coeff, mask, 3, residual.contiguous())
        return dx, None, ds


def _point(x, conv):
    if conv.stride == (2, 2):
        x = subsample_packed(x)
    return Projection.apply(x, conv.weight)


def _features(body, coefficients, image):
    fallback = partial(IntermediateLayerGetter.forward, body)
    if (
        not body.training
        or not torch.is_grad_enabled()
        or image.device.type != "npu"
        or image.dtype != torch.float32
        or image.ndim != 4
        or image.shape[1] != 3
        or not 0 < len(image) <= 8
        # Avoid a one-pixel last stage, where CANN changes its reduction order.
        or min(image.shape[2:]) < 64
        or max(image.shape[2:]) > 1536
        or torch.is_autocast_enabled("npu")
        or not torch.npu.conv.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
    ):
        return fallback(image)
    import torch_npu

    if torch_npu.get_npu_format(image) not in (0, 2):
        return fallback(image)
    try:
        with torch.npu.device(image.device):
            x = pack(stem(body, image, coefficients))
            branch = x
            last = body.layer4[-1]
            for layer in (body.layer1, body.layer2, body.layer3, body.layer4):
                for b in layer:
                    y = _Affine.apply(
                        _point(x, b.conv1), coefficients(b.bn1), None, False
                    )
                    if b.conv2.stride == (1, 1):
                        y = Projection.apply(y, b.conv2.weight)
                    else:
                        # Strided spatial filters use CANN's native input gradient.
                        y = pack(b.conv2(unpack(y)))
                    y = _Affine.apply(y, coefficients(b.bn2), None, False)
                    skip = branch
                    if b.downsample is not None:
                        conv, norm = b.downsample
                        skip = _Affine.apply(
                            _point(skip, conv), coefficients(norm), None, True
                        )
                    y = _point(y, b.conv3)
                    if b is last:
                        x = _Affine.apply(y, coefficients(b.bn3), skip, False)
                    else:
                        x, branch = _Fork.apply(y, coefficients(b.bn3), skip)
            return OrderedDict([("0", unpack(x))])
    except (ValueError, RuntimeError) as exc:
        body.forward = fallback
        logger.warning("Using standard DETR backbone after projection error: %s", exc)
        return fallback(image)


def optimize_backbone(body, block_type, coefficients):
    if (
        type(body) is not IntermediateLayerGetter
        or body.return_layers != {"layer4": "0"}
        or tuple(body.keys())
        != ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
        or not torch.npu.conv.allow_hf32
    ):
        return
    layers = (body.layer1, body.layer2, body.layer3, body.layer4)
    if tuple(map(len, layers)) != (3, 4, 6, 3):
        return
    for layer in layers:
        for b in layer:
            if type(b) is not block_type or type(b.relu) is not nn.ReLU:
                return
            m = b.conv2
            if (
                type(m) is not nn.Conv2d
                or m.bias is not None
                or m.kernel_size != (3, 3)
                or m.padding != (1, 1)
                or m.padding_mode != "zeros"
                or m.stride not in ((1, 1), (2, 2))
                or m.in_channels != m.out_channels
                or m.groups != 1
                or m.dilation != (1, 1)
            ):
                return
            convs = [b.conv1, b.conv3]
            if b.downsample is not None:
                if (
                    len(b.downsample) != 2
                    or type(b.downsample[1]) is not FrozenBatchNorm2d
                ):
                    return
                convs.append(b.downsample[0])
            if any(
                type(m) is not nn.Conv2d
                or m.bias is not None
                or m.kernel_size != (1, 1)
                or m.padding != (0, 0)
                or m.stride not in ((1, 1), (2, 2))
                or m.groups != 1
                or m.dilation != (1, 1)
                for m in convs
            ):
                return
    if all(
        build() is not None
        for build in (build_cube, build_conv, build_gradient, _kernel)
    ):
        body.forward = partial(_features, body, coefficients)
