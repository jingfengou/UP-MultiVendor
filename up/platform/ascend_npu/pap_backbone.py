"""PAP's ResNet50 training path. Frozen batch statistics still have trainable affine weights."""

import ctypes
from functools import lru_cache, partial

import torch
from torch import nn

from up.models.backbones.resnet import Bottleneck, ResNet
from up.utils.general.log_helper import default_logger as logger
from up.utils.model.bn_helper import FrozenBatchNorm2d

from .compiler import active_stream, compile_kernel
from .cube_conv import build_cube
from .packed_conv import Packed, build_conv, build_stats, pack, unpack
from .packed_resnet import build_residual
from .subsample import subsample_packed

# A tile contains 512 spatial positions from one eight-channel group.
# At 16x16 two images share a tile. Larger maps use contiguous pieces.
_GRAD = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<unsigned R> __aicore__ inline void reduce8(const LocalTensor<float>& v){
    if constexpr(R>1){
        Add(v,v,v[R*4],R*4);
        reduce8<R/2>(v);
    }
}
}
template<int Mode, unsigned Rows>
__global__ __aicore__ void pap_dx(GM_ADDR X, GM_ADDR DY, GM_ADDR Output, GM_ADDR AB,
                                    GM_ADDR DX,GM_ADDR SK,GM_ADDR Partial,unsigned parts,unsigned c,unsigned area){
    constexpr unsigned Count=Rows*8, L=Count+64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem,(8*L+2*c)*4+Count/8);
    auto buf=mem.Get<float>();
    auto ab=buf[8*L];auto bits=ab[2*c].ReinterpretCast<uint8_t>();
    GlobalTensor<float> x,dy,out,coeff,dx,skip,part;
    x.SetGlobalBuffer((__gm__ float*)X);
    dy.SetGlobalBuffer((__gm__ float*)DY);
    out.SetGlobalBuffer((__gm__ float*)Output);
    coeff.SetGlobalBuffer((__gm__ float*)AB);
    dx.SetGlobalBuffer((__gm__ float*)DX);
    skip.SetGlobalBuffer((__gm__ float*)SK);
    part.SetGlobalBuffer((__gm__ float*)Partial);
    DataCopy(ab,coeff,2*c);
    unsigned take=area>=Rows?Rows:area;
    uint16_t packets=Rows/take;
    unsigned cols=area/take;
    DataCopyExtParams read{packets,take*32,(c-8)*area*4,0,0};
    DataCopyExtParams write{packets,take*32,0,(c-8)*area*4,0};
    DataCopyPadExtParams<float> pad{false,0,0,0.f};
    BinaryRepeatParams broad(1,1,0,8,8,0);
    for(int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    unsigned turn=0;
    for(unsigned t=GetBlockIdx();t<parts*c/8;t+=GetBlockNum()){
        int id=turn++&1;
        auto a=buf[4*L*id];
        auto g=a[L],y=a[2*L],z=a[3*L];
        unsigned section=t/(c/8),ch=t*8-section*c;
        unsigned offset=(section/cols)*packets*c*area+ch*area+(section%cols)*Count;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        DataCopyPad(a,x[offset],read,pad);
        DataCopyPad(g,dy[offset],read,pad);
        if constexpr(Mode)DataCopyPad(y,out[offset],read,pad);
        SetFlag<HardEvent::MTE2_V>(id);WaitFlag<HardEvent::MTE2_V>(id);
        Sub(a,a,ab[ch],64,Count/64,broad);
        if constexpr (Mode){
            CompareScalar(bits,y,0.f,CMPMODE::GT,Count);
            Select(z,bits,g,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,Count);
            Mul(y,z,ab[c+ch],64,Count/64,broad);
            Mul(a,a,z,Count);
            Add(g,z,z[Count/2],Count/2);
        }else{
            Mul(y,g,ab[c+ch],64,Count/64,broad);
            Mul(a,a,g,Count);
            Add(g,g,g[Count/2],Count/2);
        }
        reduce8<Rows>(a);
        reduce8<Rows/2>(g);
        SetFlag<HardEvent::V_MTE3>(id);WaitFlag<HardEvent::V_MTE3>(id);
        DataCopyPad(dx[offset],y,write);
        if constexpr(Mode==2)DataCopyPad(skip[offset],z,write);
        DataCopy(part[t*8],a,8);
        DataCopy(part[parts*c+t*8],g,8);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void papgrad(void* stream,unsigned char* x,unsigned char* dy,unsigned char* out,
             unsigned char* ab,unsigned char* dx,unsigned char* skip,unsigned char* p,
             unsigned chunks,unsigned c,unsigned area,unsigned mode){
#define GO(m,r) pap_dx<m,r><<<48,nullptr,stream>>>(x,dy,out,ab,dx,skip,p,chunks,c,area)
    if(mode==0){GO(0,512);}else if(mode==1){GO(1,512);}else{GO(2,512);}
#undef GO
}
"""


@lru_cache(maxsize=1)
def _build_grad():
    return compile_kernel(
        _GRAD, "papgrad", [ctypes.c_void_p] * 8 + [ctypes.c_uint32] * 4
    )


class _FixedStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps, skip, activate):
        n, groups, h, w, _ = x.shape
        if n != 16 or w != h or h not in (16, 32, 64, 128) or not 0 < groups <= 256:
            raise ValueError("Unsupported PAP feature grid")
        if any(
            v.device != x.device
            or v.dtype != torch.float32
            or not v.is_contiguous()
            or v.shape != (groups * 8,)
            for v in (weight, bias, mean, var)
        ):
            raise ValueError(
                "Expected one FP32 vector for each normalization parameter"
            )
        y = torch.empty_like(x)
        args = [
            active_stream(),
            *(t.data_ptr() for t in (x, y, weight, bias, mean, var)),
        ]
        shape = (n, groups * 8, h, w, eps)
        launch = build_stats()
        status = launch(*args, None, 0, *shape)
        if status > 0:
            workspace = x.new_empty((status,), dtype=torch.uint8)
            status = launch(*args, workspace.data_ptr(), status, *shape)
        if status:
            raise RuntimeError(f"CANN BNInfer failed ({status})")
        if skip is not None:
            if (
                skip.shape != y.shape
                or not skip.is_contiguous()
                or skip.device != y.device
                or skip.dtype != y.dtype
            ):
                raise ValueError("Unexpected PAP residual")
            if any(ctx.needs_input_grad):
                y = torch.relu_(y + skip)
            else:
                result = torch.empty_like(y)
                build_residual()(
                    active_stream(),
                    y.data_ptr(),
                    skip.data_ptr(),
                    result.data_ptr(),
                    result.numel(),
                )
                return result
        elif activate:
            y.relu_()
        ctx.save_for_backward(x, weight, mean, var, y)
        ctx.eps = eps
        ctx.mode = 2 if skip is not None else int(activate)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, mean, var, output = ctx.saved_tensors
        n, groups, h, w, lanes = x.shape
        channels = groups * lanes
        count = n * h * w // 512
        with torch.npu.device(x.device):
            grad = grad.contiguous()
            inv = (var + ctx.eps).rsqrt()
            coeff = torch.cat((mean, weight * inv))
            parts = x.new_empty((2, count, channels))
            dx = torch.empty_like(x)
            dskip = torch.empty_like(x) if ctx.mode == 2 else None
            _build_grad()(
                active_stream(),
                x.data_ptr(),
                grad.data_ptr(),
                output.data_ptr(),
                coeff.data_ptr(),
                dx.data_ptr(),
                dskip.data_ptr() if dskip is not None else None,
                parts.data_ptr(),
                count,
                channels,
                h * w,
                ctx.mode,
            )
            # Only the affine weights are trainable. Running statistics stay fixed.
            dw, db = parts.sum(1).unbind()
            return dx, dw * inv, db, None, None, None, dskip, None


def _pair(x, conv, norm, skip=None, *, activate=True):
    stride = conv.stride[0]
    if stride == 2 and conv.kernel_size == (1, 1):
        x = subsample_packed(x)
        stride = 1
    y = Packed.apply(x, conv.weight, stride, conv.padding[0])
    return _FixedStats.apply(
        y,
        norm.weight,
        norm.bias,
        norm.running_mean,
        norm.running_var,
        norm.eps,
        skip,
        activate,
    )


def _stage(layer, x):
    for b in layer:
        y = _pair(x, b.conv1, b.norm1)
        y = _pair(y, b.conv2, b.norm2)
        skip = (
            _pair(x, *b.downsample, activate=False) if b.downsample is not None else x
        )
        x = _pair(y, b.conv3, b.norm3, skip)
    return x


def _supported(net):
    if (
        list(net.out_layers) != [1, 2, 3, 4]
        or list(net.frozen_layers) != [0, 1]
        or any(net.segments)
    ):
        return False
    layers = (net.layer1, net.layer2, net.layer3, net.layer4)
    if tuple(map(len, layers)) != (3, 4, 6, 3):
        return False
    for layer in layers:
        for b in layer:
            if (
                type(b) is not Bottleneck
                or b.drop_path is not None
                or type(b.relu) is not nn.ReLU
            ):
                return False
            pairs = [(b.conv1, b.norm1), (b.conv2, b.norm2), (b.conv3, b.norm3)]
            if b.downsample is not None:
                if type(b.downsample) is not nn.Sequential or len(b.downsample) != 2:
                    return False
                pairs.append(tuple(b.downsample))
            for conv, norm in pairs:
                if (
                    type(conv) is not nn.Conv2d
                    or conv.bias is not None
                    or conv.groups != 1
                    or conv.dilation != (1, 1)
                    or conv.padding_mode != "zeros"
                    or conv.kernel_size not in ((1, 1), (3, 3))
                    or conv.stride not in ((1, 1), (2, 2))
                    or conv.padding != (conv.kernel_size[0] // 2,) * 2
                    or conv.in_channels % 16
                    or conv.out_channels % 32
                    or type(norm) is not FrozenBatchNorm2d
                    or norm.training
                    or not norm.affine
                    or not norm.track_running_stats
                ):
                    return False
    return True


def accepts_image(net, image):
    if (
        not net.training
        or not torch.is_grad_enabled()
        or image.device.type != "npu"
        or image.shape != (16, 3, 512, 512)
        or image.dtype != torch.float32
        or torch.is_autocast_enabled("npu")
        or torch.npu.conv.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False
    import torch_npu

    return torch_npu.get_npu_format(image) in (0, 2)


def backbone_levels(net, image):
    x = pack(net.layer0(image))
    for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
        x = _stage(stage, x)
        yield x


def _features(net, input):
    image = input["image"]
    if not accepts_image(net, image):
        return ResNet.forward(net, input)
    try:
        with torch.npu.device(image.device):
            outputs = [unpack(x) for x in backbone_levels(net, image)]
            return {"features": outputs, "strides": net.get_outstrides()}
    except (ValueError, RuntimeError) as exc:
        net.forward = partial(ResNet.forward, net)
        logger.warning("Using standard PAP backbone after CANN error: %s", exc)
        return ResNet.forward(net, input)


def optimize_pap_backbone(model):
    for net in model.modules():
        if type(net) is not ResNet or not _supported(net):
            continue
        if any(
            build() is None
            for build in (
                build_conv,
                build_cube,
                build_stats,
                build_residual,
                _build_grad,
            )
        ):
            return
        net.forward = partial(_features, net)
