"""Training-only specializations of DETR's frozen ResNet stages on Ascend."""

import ctypes
from functools import lru_cache

import torch
from torch import nn
from torchvision.models.resnet import Bottleneck

from up.tasks.det.plugins.detr.models.detr import OfficialDetr
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher

from .compiler import active_stream, compile_kernel
from .detr_matcher import DecoderMatcher

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t width = 4096;

template <HardEvent E>
__aicore__ inline void waitFor() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
}

// A tile never crosses channel boundaries. DataCopyPad also handles odd H*W.
template<bool backward, bool residual>
__global__ __aicore__ void affine_relu(GM_ADDR data, GM_ADDR affine, GM_ADDR extra,
    GM_ADDR output, GM_ADDR dskip, uint32_t channels, uint32_t spatial, uint32_t tasks) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (3 * width + 2 * channels) * sizeof(float) + width / 8);
    auto x = storage.Get<float>();
    auto y = x[width];
    auto w = x[2 * width];
    auto ab = x[3 * width];
    auto bits = x[3 * width + 2 * channels].ReinterpretCast<uint8_t>();
    GlobalTensor<float> src, params, dst, other, ds;
    src.SetGlobalBuffer((__gm__ float*)data);
    params.SetGlobalBuffer((__gm__ float*)affine);
    other.SetGlobalBuffer((__gm__ float*)extra);
    dst.SetGlobalBuffer((__gm__ float*)output);
    ds.SetGlobalBuffer((__gm__ float*)dskip);
    DataCopy(ab, params, channels * 2);
    waitFor<HardEvent::MTE2_S>();
    const uint32_t sections = (spatial + width - 1) / width;
    for (uint32_t t = GetBlockIdx(); t < tasks; t += GetBlockNum()) {
        const uint32_t row = t / sections;
        const uint32_t column = (t % sections) * width;
        const uint32_t offset = row * spatial + column;
        uint32_t length = spatial - column;
        if (length > width) length = width;
        DataCopyExtParams chunk{1, length * 4, 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(x, src[offset], chunk, pad);
        if constexpr (backward || residual) DataCopyPad(y, other[offset], chunk, pad);
        uint32_t c = row % channels;
        float scale = ab.GetValue(c);
        waitFor<HardEvent::MTE2_V>();
        if constexpr (backward) {
            const uint32_t n = ((length + 255) / 256) * 256;
            CompareScalar(bits, y, 0.0f, CMPMODE::GT, n);
            Select(w, bits, x, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            Muls(x, w, scale, length);
        } else {
            Muls(x, x, scale, length);
            Adds(x, x, ab.GetValue(c + channels), length);
            if constexpr (residual) Add(x, x, y, length);
            Relu(x, x, length);
        }
        waitFor<HardEvent::V_MTE3>();
        DataCopyPad(dst[offset], x, chunk);
        if constexpr (backward && residual) DataCopyPad(ds[offset], w, chunk);
        waitFor<HardEvent::MTE3_MTE2>();
        waitFor<HardEvent::MTE3_V>();
    }
}

extern "C" void frozen(void* stream, unsigned char* x, unsigned char* params, unsigned char* other,
                       unsigned char* out, unsigned char* ds, uint32_t batch, uint32_t channels,
                       uint32_t spatial, uint32_t mode) {
    unsigned tasks = batch * channels * ((spatial + width - 1) / width);
    unsigned blocks = tasks < 48 ? tasks : 48;
    #define RUN(b,r) affine_relu<b,r><<<blocks,nullptr,stream>>>(x,params,other,out,ds,channels,spatial,tasks)
    switch (mode) {
        case 0: RUN(false,false); break;
        case 1: RUN(false,true); break;
        case 2: RUN(true,false); break;
        case 3: RUN(true,true); break;
    }
    #undef RUN
}
"""


@lru_cache(maxsize=1)
def build_affine():
    return compile_kernel(
        _SOURCE, "frozen", [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 4
    )


def _run(x, coeff, extra, mode):
    out = torch.empty_like(x)
    skip = torch.empty_like(x) if mode == 3 else None
    with torch.npu.device(x.device):
        stream = active_stream()
        build_affine()(
            stream,
            x.data_ptr(),
            coeff.data_ptr(),
            extra.data_ptr() if extra is not None else None,
            out.data_ptr(),
            skip.data_ptr() if skip is not None else None,
            x.size(0),
            x.size(1),
            x.size(2) * x.size(3),
            mode,
        )
    return out, skip


class _FrozenReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff, residual):
        ctx.mode = int(residual is not None)
        result, _ = _run(x, coeff, residual, ctx.mode)
        ctx.save_for_backward(result, coeff)
        return result

    @staticmethod
    def backward(ctx, grad):
        output, coeff = ctx.saved_tensors
        dx, dskip = _run(grad.contiguous(), coeff, output, ctx.mode + 2)
        return dx, None, dskip


def _activate(bn, x, skip=None):
    if (
        not x.is_contiguous()
        or x.dtype != torch.float32
        or not 0 < x.numel() < 2**31
        or x.size(1) > 2048
        or x.size(1) % 8
        or (
            skip is not None
            and (
                not skip.is_contiguous()
                or skip.shape != x.shape
                or skip.device != x.device
                or skip.dtype != x.dtype
            )
        )
    ):
        return torch.relu(bn(x) if skip is None else bn(x) + skip)
    return _FrozenReLU.apply(x, _coefficients(bn), skip)


def _coefficients(bn):
    # DETR stores immutable buffers. A new checkpoint or device requires fresh coefficients.
    key = tuple(
        (t.data_ptr(), t._version)
        for t in (bn.weight, bn.running_var, bn.bias, bn.running_mean)
    )
    if getattr(bn, "_ascend_key", None) != key:
        scale = bn.weight * (bn.running_var + 1e-5).rsqrt()
        bn._ascend_coeff = torch.cat((scale, bn.bias - bn.running_mean * scale))
        bn._ascend_key = key
    return bn._ascend_coeff


class _FrozenBlock(Bottleneck):
    def __init__(self, source):
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        self.downsample = source.downsample
        self.stride = source.stride
        self.training = source.training

    def forward(self, x):
        if (
            not self.training
            or x.device.type != "npu"
            or torch.is_autocast_enabled("npu")
        ):
            return super().forward(x)
        y = _activate(self.bn1, self.conv1(x))
        y = _activate(self.bn2, self.conv2(y))
        y = self.conv3(y)
        skip = self.downsample(x) if self.downsample is not None else x
        return _activate(self.bn3, y, skip)


def optimize_detr_training(model):
    from .detr_backbone import optimize_backbone
    from .detr_giou import optimize_giou

    for module in model.modules():
        if not isinstance(module, OfficialDetr):
            continue
        matcher = module.criterion.matcher
        if type(matcher) is HungarianMatcher:
            module.criterion.matcher = DecoderMatcher(
                matcher.cost_class, matcher.cost_bbox, matcher.cost_giou
            ).train(matcher.training)
            optimize_giou(module.criterion)
        if build_affine() is None:
            continue
        body = module.detector.backbone[0].body
        for layer in (body.layer1, body.layer2, body.layer3, body.layer4):
            for i, block in enumerate(layer):
                if type(block) is Bottleneck and all(
                    type(bn) is FrozenBatchNorm2d
                    for bn in (block.bn1, block.bn2, block.bn3)
                ):
                    layer[i] = _FrozenBlock(block)
        optimize_backbone(body, _FrozenBlock, _coefficients)
