"""FP32 masked encoder attention specialized for Ascend 910B2C."""

import ctypes
import math
from contextvars import ContextVar
from functools import lru_cache, partial

import torch
from torch import nn
from torch.nn import functional as F

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<HardEvent E>
__aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
// Reduce each 64-element vector, then the summaries for each row.
// Brcb duplicates the row statistic into an eight-float block.
template<int L,bool Max>
__aicore__ inline void stat(const LocalTensor<float>& b, const LocalTensor<float>& x,
                             const LocalTensor<float>& a, const LocalTensor<float>& v){
    constexpr int j=L/64;
    if constexpr(Max){
        WholeReduceMax(a,x,64,4*j,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(a[4*j],x[4*L],64,4*j,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(v,a,j,8,1,1,j/8,ReduceOrder::ORDER_ONLY_VALUE);
    }else{
        WholeReduceSum(a,x,64,4*j,1,1,8);
        WholeReduceSum(a[4*j],x[4*L],64,4*j,1,1,8);
        WholeReduceSum(v,a,j,8,1,1,j/8);
    }
    Brcb(b,v,1,BrcbRepeatParams(1,8));
}
}
template<int L>
__global__ __aicore__ void detr_padding_softmax(GM_ADDR In,GM_ADDR Bias,GM_ADDR Out,
                                                uint32_t n,uint32_t rows,uint32_t columns){
    GlobalTensor<float> input,bias,output;
    input.SetGlobalBuffer((__gm__ float*)In);
    output.SetGlobalBuffer((__gm__ float*)Out);
    bias.SetGlobalBuffer((__gm__ float*)Bias);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,(8*L+L+512)*4);
    auto x=buf.Get<float>();
    auto mask=x[8*L];
    auto scratch=mask[L];
    auto vals=scratch[256];
    auto repeated=vals[64];
    BinaryRepeatParams broad(1,1,0,8,8,0);
    const uint32_t nt=(rows+7)/8;
    const uint32_t pitch=L/8-(columns+7)/8;
    uint32_t previous=0xffffffff;
    for(uint32_t tile=GetBlockIdx();tile<nt*n;tile+=GetBlockNum()){
        const uint32_t batch=tile/nt;
        const uint32_t row=(tile-batch*nt)*8;
        const uint32_t offset=(batch*rows+row)*columns;
        uint16_t take=rows-row<8?rows-row:8;
        DataCopyExtParams rd{take,columns*4,0,pitch,0};
        DataCopyExtParams wr{take,columns*4,pitch,0,0};
        DataCopyPadExtParams<float> pad{true,0,static_cast<uint8_t>((8-columns%8)%8),0.f};
        // Empty lanes must stay finite before adding the padded bias.
        Duplicate(x,0.f,8*L);
        fence<HardEvent::V_MTE2>();
        DataCopyPad(x,input[offset],rd,pad);
        if(batch!=previous)DataCopy(mask,bias[batch*L],L);
        previous=batch;
        fence<HardEvent::MTE2_V>();
        for(int i=0;i<8;++i)Add(x[i*L],x[i*L],mask,L);
        stat<L,true>(repeated,x,scratch,vals);
        for(int i=0;i<8;++i)Sub(x[i*L],x[i*L],repeated[8*i],64,L/64,broad);
        Exp(x,x,8*L);
        stat<L,false>(repeated,x,scratch,vals);
        for(int i=0;i<8;++i)Div(x[i*L],x[i*L],repeated[8*i],64,L/64,broad);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(output[offset],x,wr);
        fence<HardEvent::MTE3_V>();
    }
}
extern "C" void dmask(void* stream,unsigned char* in,unsigned char* bias,unsigned char*out,
                        unsigned batch,unsigned m,unsigned s){
    #define RUN(L) detr_padding_softmax<L><<<48,nullptr,stream>>>(in,bias,out,batch,m,s)
    if(s<=512)RUN(512);
    else if(s<=1024)RUN(1024);
    else if(s<=1536)RUN(1536);
    else RUN(2048);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(_SOURCE, "dmask", [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 3)


class _MaskedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask):
        batch, heads, length, keys = scores.shape
        bias = scores.new_full((batch, math.ceil(keys / 512) * 512), -math.inf)
        bias[:, :keys].masked_fill_(~mask, 0.0)
        weights = torch.empty_like(scores)
        with torch.npu.device(scores.device):
            _kernel()(
                active_stream(),
                scores.data_ptr(),
                bias.data_ptr(),
                weights.data_ptr(),
                batch,
                heads * length,
                keys,
            )
        ctx.save_for_backward(weights)
        return weights

    @staticmethod
    def backward(ctx, grad):
        (weights,) = ctx.saved_tensors
        return torch.ops.aten._softmax_backward_data(
            grad, weights, -1, weights.dtype
        ), None


_encoder_padding = ContextVar("detr_encoder_padding", default=None)


def _encoder_forward(encoder, src, mask=None, src_key_padding_mask=None, pos=None):
    """Keep the expanded padding alive for one encoder call, across its layers."""
    if not encoder.training:
        return type(encoder).forward(encoder, src, mask, src_key_padding_mask, pos)
    token = _encoder_padding.set(())
    try:
        return type(encoder).forward(encoder, src, mask, src_key_padding_mask, pos)
    finally:
        _encoder_padding.reset(token)


def _expand_padding(mask, length, batch):
    return mask[:, None, None, :].expand(batch, 1, length, length).contiguous()


def _padding(mask, length, batch):
    if mask.is_inference():
        return _expand_padding(mask, length, batch)
    item = _encoder_padding.get()
    if item is None:
        return _expand_padding(mask, length, batch)
    if item and item[0] is mask and item[1] == mask._version:
        return item[2]
    padding = _expand_padding(mask, length, batch)
    _encoder_padding.set((mask, mask._version, padding))
    return padding


def _attention(
    layer,
    query,
    key,
    value,
    key_padding_mask=None,
    need_weights=True,
    attn_mask=None,
    average_attn_weights=False,
    is_causal=False,
):
    mask = key_padding_mask
    if (
        query is not key
        or key is value
        or query.device.type != "npu"
        or query.dtype != torch.float32
        or query.ndim != 3
        or value.shape != query.shape
        or not 512 <= query.size(0) <= 2048
        or not 0 < query.size(1) * layer.num_heads * query.size(0) ** 2 < 2**31
        or mask is None
        or mask.dtype != torch.bool
        or mask.device != query.device
        or mask.shape != (query.size(1), query.size(0))
        or average_attn_weights
        or attn_mask is not None
        or is_causal
        or torch.is_autocast_enabled("npu")
        or torch.jit.is_tracing()
    ):
        return nn.MultiheadAttention.forward(
            layer,
            query,
            key,
            value,
            key_padding_mask,
            need_weights,
            attn_mask,
            average_attn_weights,
            is_causal,
        )
    length, batch, width = query.shape
    heads, dim = layer.num_heads, layer.head_dim
    # Match DETR's three distinct projections, pre-matmul scaling and RNG order.
    from .detr_dropout import prepare

    token = prepare(query, layer, need_weights)
    projected = [
        F.linear(t, w, b)
        for t, w, b in zip(
            (query, key, value),
            layer.in_proj_weight.chunk(3),
            layer.in_proj_bias.chunk(3),
            strict=True,
        )
    ]
    if (
        not need_weights
        and not torch.npu.matmul.allow_hf32
        and layer.dropout in (0.0, 0.1)
    ):
        import torch_npu

        q, k, v = projected
        # FlashAttentionScore requires the entire query axis in the padding
        # mask. One mask per batch item is shared by all eight heads.
        padding = _padding(mask, length, batch)
        q = q * math.sqrt(1.0 / dim)
        if token is not None:
            from .detr_dropout import apply_dropout

            context = apply_dropout(q, k, v, padding, token)
            return F.linear(context, layer.out_proj.weight, layer.out_proj.bias), None

        context = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            heads,
            "SBH",
            atten_mask=padding,
            scale=1.0,
            keep_prob=1.0 - layer.dropout if layer.training else 1.0,
        )[0]
        return F.linear(context, layer.out_proj.weight, layer.out_proj.bias), None

    q, k, v = (t.view(length, batch * heads, dim).transpose(0, 1) for t in projected)
    scores = torch.bmm(q * math.sqrt(1.0 / dim), k.transpose(1, 2)).view(
        batch, heads, length, length
    )
    weights = _MaskedSoftmax.apply(scores.contiguous(), mask).view(
        batch * heads, length, length
    )
    if layer.training and layer.dropout:
        weights = F.dropout(weights, p=layer.dropout)
    context = torch.bmm(weights, v).transpose(0, 1).contiguous()
    output = F.linear(
        context.view(length * batch, width), layer.out_proj.weight, layer.out_proj.bias
    )
    return output.view(length, batch, width), (
        weights.view(batch, heads, length, length) if need_weights else None
    )


def _post(block, src, src_mask=None, src_key_padding_mask=None, pos=None):
    """Post-norm DETR consumes only the attention output, never the score matrix."""
    if (
        src_mask is not None
        or src_key_padding_mask is None
        or src_key_padding_mask.dtype != torch.bool
        or src_key_padding_mask.device != src.device
        or src.ndim != 3
        or src_key_padding_mask.shape != (src.size(1), src.size(0))
        or pos is None
        or src.device.type != "npu"
        or src.dtype != torch.float32
        or not 512 <= src.size(0) <= 2048
        or not 0 < src.size(1) <= 8
        or torch.is_autocast_enabled("npu")
        or torch.jit.is_tracing()
    ):
        return type(block).forward_post(block, src, src_mask, src_key_padding_mask, pos)
    query = block.with_pos_embed(src, pos)
    branch = block.self_attn(
        query,
        query,
        value=src,
        attn_mask=src_mask,
        key_padding_mask=src_key_padding_mask,
        need_weights=False,
    )[0]
    src = block.norm1(src + block.dropout1(branch))
    branch = block.linear2(block.dropout(block.activation(block.linear1(src))))
    return block.norm2(src + block.dropout2(branch))


def optimize_padding(encoder):
    import torch_npu

    from up.tasks.det.plugins.detr.official.transformer import (
        TransformerEncoder,
        TransformerEncoderLayer,
    )

    if _kernel() is None:
        return
    for block in encoder.layers:
        layer = block.self_attn
        if (
            type(layer) is nn.MultiheadAttention
            and layer.embed_dim == layer.kdim == layer.vdim == 256
            and layer.num_heads == 8
            and layer.in_proj_weight is not None
            and layer.in_proj_bias is not None
            and layer.bias_k is None
            and layer.bias_v is None
            and not layer.add_zero_attn
            and not layer.batch_first
        ):
            layer.forward = partial(_attention, layer)
            if (
                type(block) is TransformerEncoderLayer
                and not block.normalize_before
                and hasattr(torch_npu, "npu_fusion_attention")
                and torch_npu.__version__.split("+")[0].startswith("2.7.1")
            ):
                block.forward_post = partial(_post, block)

    if (
        type(encoder) is TransformerEncoder
        and encoder.training
        and "forward" not in vars(encoder)
        and all(
            type(block) is TransformerEncoderLayer
            and getattr(block.forward_post, "func", None) is _post
            for block in encoder.layers
        )
    ):
        encoder.forward = partial(_encoder_forward, encoder)
