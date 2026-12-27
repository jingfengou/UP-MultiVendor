"""FP32 interpolation of the paired PAP rank curves on Ascend 910B2C."""

import ctypes
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from up.tasks.det.models.losses.parameterized_ap import (
    ParameterizedAPLoss,
    _coefficients,
    _RankCurves,
)

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t tile = 4096;

template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

// Each curve is represented by five left knots, five values and five slopes.
template <bool saveSlope>
__aicore__ inline void interpolate(LocalTensor<float> x, LocalTensor<float> coeff,
        LocalTensor<float> result, LocalTensor<float> derivative, LocalTensor<float> tmp,
        LocalTensor<float> slope, LocalTensor<uint8_t> mask, uint32_t n) {
    const auto mode = SELMODE::VSEL_TENSOR_TENSOR_MODE;
    for (uint32_t k = 0; k < 5; ++k) {
        const float left = coeff.GetValue(k);
        const float v = coeff.GetValue(5 + k);
        const float m = coeff.GetValue(10 + k);
        if (k == 0) {
            Adds(result, x, -left, n);
            Muls(result, result, m, n);
            Adds(result, result, v, n);
            if constexpr (saveSlope) Duplicate(derivative, m, n);
        } else {
            // Equality belongs to the preceding interval, except at repeated zeros.
            if (left == 0.0f) {
                CompareScalar(mask, x, left, CMPMODE::GE, n);
            } else {
                CompareScalar(mask, x, left, CMPMODE::GT, n);
            }
            Adds(tmp, x, -left, n);
            Muls(tmp, tmp, m, n);
            Adds(tmp, tmp, v, n);
            Select(result, mask, tmp, result, mode, n);
            if constexpr (saveSlope) {
                Duplicate(slope, m, n);
                Select(derivative, mask, slope, derivative, mode, n);
            }
        }
    }
}
}

__global__ __aicore__ void pap_interpolate(
    GM_ADDR input, GM_ADDR coeffs, GM_ADDR first, GM_ADDR second, GM_ADDR slopeOut,
    uint32_t length) {
    GlobalTensor<float> in, table, a, b, m;
    in.SetGlobalBuffer((__gm__ float*)input);
    table.SetGlobalBuffer((__gm__ float*)coeffs);
    a.SetGlobalBuffer((__gm__ float*)first);
    b.SetGlobalBuffer((__gm__ float*)second);
    m.SetGlobalBuffer((__gm__ float*)slopeOut);
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    pipe.InitBuffer(memory, (6 * tile + 32) * sizeof(float) + tile / 8);
    auto x = memory.Get<float>();
    auto y1 = x[tile];
    auto y2 = x[2 * tile];
    auto deriv = x[3 * tile];
    auto tmp = x[4 * tile];
    auto slope = x[5 * tile];
    auto co = x[6 * tile];
    auto mask = x[6 * tile + 32].ReinterpretCast<uint8_t>();
    DataCopy(co, table, 32);
    Fence<HardEvent::MTE2_S>();
    for (uint32_t start = tile * GetBlockIdx(); start < length; start += tile * GetBlockNum()) {
        uint32_t n = length - start < tile ? length - start : tile;
        DataCopy(x, in[start], n);
        Fence<HardEvent::MTE2_V>();
        interpolate<false>(x, co, y1, deriv, tmp, slope, mask, n);
        interpolate<true>(x, co[15], y2, deriv, tmp, slope, mask, n);
        Fence<HardEvent::V_MTE3>();
        DataCopy(a[start], y1, n);
        DataCopy(b[start], y2, n);
        DataCopy(m[start], deriv, n);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::V_MTE2>();
    }
}

__global__ __aicore__ void pap_rank_pair(GM_ADDR XX,GM_ADDR P,GM_ADDR CC,
       GM_ADDR A,GM_ADDR B,GM_ADDR D,uint32_t rows){
  GlobalTensor<float> x,p,coeff,first,second,derivative;
  x.SetGlobalBuffer((__gm__ float*)XX);
  p.SetGlobalBuffer((__gm__ float*)P);
  coeff.SetGlobalBuffer((__gm__ float*)CC);
  first.SetGlobalBuffer((__gm__ float*)A);
  second.SetGlobalBuffer((__gm__ float*)B);
  derivative.SetGlobalBuffer((__gm__ float*)D);
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf,(6*tile+1024)*sizeof(float)+3*tile/8);
  auto delta=buf.Get<float>();
  auto h1=delta[tile],h2=h1[tile],grad=h2[tile],tmp=grad[tile],slope=tmp[tile];
  auto co=slope[tile],pos=co[32],sc=pos[128],lanes=sc[32];
  auto mask=co[1024].ReinterpretCast<uint8_t>();
  auto ge=mask[tile/8],le=ge[tile/8];
  DataCopy(co,coeff,32); DataCopy(pos,p,128);
  Fence<HardEvent::MTE2_S>();
  // Each repeat subtracts 64 positives from one score. Two repeats
  // per row cover all 128 positives without storing a dense difference.
  const BinaryRepeatParams offsets(1,0,1,16,1,0);
  for(unsigned start=GetBlockIdx()*32;start<rows;start+=32*GetBlockNum()){
   DataCopy(sc,x[start],32);
   Fence<HardEvent::MTE2_V>();
   Brcb(lanes,sc,4,BrcbRepeatParams(1,8));
   Sub(delta,lanes,pos,64,32,offsets);
   Sub(delta[64],lanes,pos[64],64,32,offsets);
   Muls(delta,delta,0.5f,tile);
   Adds(delta,delta,0.5f,tile);
   // clamp passes the incoming gradient at both endpoints.
   CompareScalar(ge,delta,0.f,CMPMODE::GE,tile);
   CompareScalar(le,delta,1.f,CMPMODE::LE,tile);
   And(ge.ReinterpretCast<uint16_t>(),ge.ReinterpretCast<uint16_t>(),le.ReinterpretCast<uint16_t>(),tile/16);
   Maxs(delta,delta,0.f,tile);
   Mins(delta,delta,1.f,tile);
   interpolate<false>(delta,co,h1,grad,tmp,slope,mask,tile);
   interpolate<true>(delta,co[15],h2,grad,tmp,slope,mask,tile);
   Select(slope,ge,grad,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,tile);
   // The unscaled difference has derivative +1/2 and -1/2.
   Muls(slope,slope,.5f,tile);
   Fence<HardEvent::V_MTE3>();
   DataCopy(first[start*128],h1,tile);
   DataCopy(second[start*128],h2,tile);
   DataCopy(derivative[start*128],slope,tile);
   Fence<HardEvent::MTE3_V>();
   Fence<HardEvent::V_MTE2>();
  }
}
extern "C" void evaluate(void* stream, unsigned char* x, unsigned char* coeffs, unsigned char* y1,
                         unsigned char* y2, unsigned char* slope, unsigned char* positive, uint32_t n) {
    if (positive) {
        pap_rank_pair<<<48, nullptr, stream>>>(x, positive, coeffs, y1, y2, slope, n);
        return;
    }
    uint32_t blocks = (n + tile - 1) / tile;
    pap_interpolate<<<blocks > 48 ? 48 : blocks, nullptr, stream>>>(x, coeffs, y1, y2, slope, n);
}
"""


@lru_cache(maxsize=1)
def build_curves():
    return compile_kernel(
        _SOURCE, "evaluate", [ctypes.c_void_p] * 7 + [ctypes.c_uint32]
    )


def paired_curves(x, coefficients):
    if (
        x.device.type != "npu"
        or x.device != coefficients.device
        or x.dtype != torch.float32
        or coefficients.dtype != torch.float32
        or coefficients.shape != (2, 15)
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("Expected NPU FP32 input and two five-segment curves")
    values = x.flatten()
    pad = -x.numel() % 256
    if pad:
        values = F.pad(values, (0, pad))
    table = F.pad(coefficients.flatten(), (0, 2))
    # Keep the saved derivative independent of the two short-lived outputs.
    outputs = [torch.empty_like(values) for _ in range(3)]
    with torch.npu.device(x.device):
        stream = active_stream()
        build_curves()(
            stream,
            values.data_ptr(),
            table.data_ptr(),
            *(y.data_ptr() for y in outputs),
            None,
            values.numel(),
        )
    return tuple(y[: x.numel()].view_as(x) for y in outputs)


class _Pairs(torch.autograd.Function):
    """Build 32 by 128 rank tiles without storing the clamped difference."""

    @staticmethod
    def forward(ctx, scores, positive, rank):
        with torch.npu.device(scores.device):
            table = F.pad(rank.flatten(), (0, 2))
            outputs = [scores.new_empty((len(scores), 128)) for _ in range(3)]
            build_curves()(
                active_stream(),
                scores.data_ptr(),
                table.data_ptr(),
                *(y.data_ptr() for y in outputs),
                positive.data_ptr(),
                len(scores),
            )
        h1, h2, slope = outputs
        ctx.save_for_backward(slope)
        ctx.mark_non_differentiable(h1)
        ctx.set_materialize_grads(False)
        return h1, h2

    @staticmethod
    def backward(ctx, ignored, grad):
        (slope,) = ctx.saved_tensors
        delta = grad * slope
        return delta.sum(1), -delta.sum(0), None


def _rank(scores, positive, rank):
    # The original path handles short tails and unaligned scores.
    if (
        positive.numel() == 128
        and 0 < len(scores) <= 131072
        and len(scores) % 32 == 0
        and not torch.are_deterministic_algorithms_enabled()
        and scores.is_contiguous()
        and _plain_grid(scores)
    ):
        # positive is normally a slice of the full positive list.
        values = positive.clone(memory_format=torch.contiguous_format)
        if _plain_grid(values):
            return _Pairs.apply(scores, values, rank)
    diff = ((scores[:, None] - positive[None]) / 2 + 0.5).clamp(0, 1)
    return _RankCurves.apply(diff, rank, paired_curves)


class _AscendAPLoss(ParameterizedAPLoss):
    """Keep the original selection, chunk size and reductions."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.register_buffer("ctrl_points", source.ctrl_points)
        self.num_topk = source.num_topk
        self.positive_chunk_size = source.positive_chunk_size
        self.loss_weight = source.loss_weight
        self.train(source.training)

    def forward(self, scores, labels, quality, valid_mask=None):
        if (
            scores.device.type != "npu"
            or scores.device != quality.device
            or scores.dtype != torch.float32
            or quality.dtype != torch.float32
            or scores.shape != labels.shape
            or scores.shape != quality.shape
            or self.ctrl_points.requires_grad
            or self.num_topk * self.positive_chunk_size >= 2**31
        ):
            return super().forward(scores, labels, quality, valid_mask)
        if valid_mask is not None:
            labels = labels.masked_fill(~valid_mask.expand_as(labels), -1)
        ignored = labels == -1
        positive_mask = labels == 1
        finite_scores, finite_quality, valid_labels, has_ignore = torch.stack(
            (
                torch.isfinite(scores).all(),
                torch.isfinite(quality).all(),
                (ignored | (labels == 0) | positive_mask).all(),
                ignored.any(),
            )
        ).tolist()
        if not (finite_scores and finite_quality and valid_labels):
            return super().forward(scores, labels, quality)
        scores, labels, quality = scores.flatten(), labels.flatten(), quality.flatten()
        pos = positive_mask.flatten().nonzero().flatten()
        if not pos.numel():
            return (scores.sum() + quality.sum()) * 0
        positive, target = scores[pos], quality[pos]
        if has_ignore:
            ids = (~ignored.flatten()).nonzero().flatten()
            scores, quality = scores[ids], quality[ids]
        if scores.numel() > self.num_topk:
            scores, ids = scores.topk(self.num_topk)
            quality = quality[ids]

        coeff = _coefficients(self.ctrl_points.to(scores))
        rank = torch.stack((coeff[4], coeff[0]))
        # Only the second output carries a gradient.
        i2 = _RankCurves.apply(quality, coeff[:2], paired_curves)[1][:, None]
        i3 = _RankCurves.apply(target, coeff[1:3], paired_curves)[1]
        i1 = _RankCurves.apply(target, coeff[2:4], paired_curves)[1]
        total = scores.new_zeros(())
        for start in range(0, positive.numel(), self.positive_chunk_size):
            end = start + self.positive_chunk_size
            h1, h2 = _rank(scores, positive[start:end], rank)
            numerator = (h2 * (1 - i2) * i3[None, start:end]).sum(0)
            total = total + (1 - i1[start:end] + numerator / (h1.sum(0) + 1e-8)).sum()
        return total / (positive.numel() + 1e-8) * self.loss_weight


def optimize_pap_loss(model):
    if build_curves() is None:
        return
    for module in model.modules():
        if type(getattr(module, "pap_loss", None)) is ParameterizedAPLoss:
            from .pap_quality import optimize_quality

            module.pap_loss = _AscendAPLoss(module.pap_loss)
            optimize_quality(module)
