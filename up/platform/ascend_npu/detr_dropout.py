"""Reuse the exact FP32 encoder attention dropout mask in CANN's backward pass."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from .compiler import compile_host

_SOURCE = r"""
#include <ATen/ATen.h>
#include <torch/library.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_dropout_gen_mask.h>
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include <mutex>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_flash_attention_score_grad.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace {
using T=at::Tensor;
struct View {
    aclTensor* p;
    explicit View(const T& t) {
        TORCH_CHECK(t.device().type()==c10::DeviceType::PrivateUse1 && t.is_contiguous(),"Expected plain NPU tensors");
        aclDataType a=t.scalar_type()==at::kFloat?ACL_FLOAT:t.scalar_type()==at::kByte?ACL_UINT8:ACL_BOOL;
        p=aclCreateTensor(t.sizes().data(),t.dim(),a,t.strides().data(),0,ACL_FORMAT_ND,t.sizes().data(),t.dim(),t.data_ptr());
        TORCH_CHECK(p,"Flash attention tensor descriptor unavailable");
    }
    ~View(){aclDestroyTensor(p);}
};

T encoder_mask(const T& query) {
    TORCH_CHECK(query.device().type()==c10::DeviceType::PrivateUse1 && query.dim()==3 &&
                query.size(1)==8 && query.size(2)==256 && query.scalar_type()==at::kFloat &&
                query.size(0)>=512 && query.size(0)<=2048,"Invalid encoder dropout shape");
    int64_t n=64*query.size(0)*query.size(0);
    auto generator=at_npu::detail::getDefaultNPUGenerator(query.device().index());
    auto* state=generator.get<at_npu::NPUGeneratorImpl>();
    std::pair<uint64_t,uint64_t> philox;
    {
        // torch_npu 2.7.1.post2 advances by 12 for one FP32 dropout draw.
        // Preserve the state used by the next encoder layer.
        std::lock_guard<std::mutex> lock(generator.mutex());
        philox=state->philox_engine_inputs(12);
    }
    auto mask=at::empty({(n+127)/128*16},query.options().dtype(at::kByte));
    View desc(mask);
    auto shape=aclCreateIntArray(&n,1);
    TORCH_CHECK(shape,"Could not create dropout mask shape");
    uint64_t size=0;
    aclOpExecutor* exec=nullptr;
    auto rc=aclnnDropoutGenMaskV2GetWorkspaceSize(
        shape,0.1,philox.first,philox.second,ACL_FLOAT,desc.p,&size,&exec);
    aclDestroyIntArray(shape);
    TORCH_CHECK(!rc,"Dropout mask shape error ",rc);
    auto tmp=at::empty({static_cast<int64_t>(size)},mask.options());
    auto stream=c10_npu::getCurrentNPUStream().stream(true);
    rc=aclnnDropoutGenMaskV2(tmp.data_ptr(),size,exec,stream);
    TORCH_CHECK(!rc,"Dropout mask generation error ",rc);
    return mask;
}

void check(const T& q,const T& k,const T& v,const T& mask,const T& drop){
    const int64_t len=q.size(0), n=q.size(1), total=n*8*len*len;
    TORCH_CHECK(q.dim()==3 && q.size(2)==256 && n>0 && n<=8 && len>=512 && len<=2048 &&
        q.sizes()==k.sizes() && q.sizes()==v.sizes() && q.scalar_type()==at::kFloat &&
        k.scalar_type()==at::kFloat && v.scalar_type()==at::kFloat && mask.scalar_type()==at::kBool &&
        mask.sizes()==at::IntArrayRef({n,1,len,len}) && drop.scalar_type()==at::kByte &&
        drop.numel()==((total+127)/128)*16, "Unexpected SBH attention tensors");
    for(const auto& t:{k,v,mask,drop})TORCH_CHECK(t.device()==q.device(),"Expected matching NPU devices");
}
std::tuple<T,T,T> attn(const T& q,const T& k,const T& v,const T& mask,const T& drop){
    check(q,k,v,mask,drop);
    auto y=at::empty_like(q);
    auto m=at::empty({q.size(1),8,q.size(0),8},q.options());
    auto sum=at::empty_like(m),empty=at::empty({0},q.options());
    View Q(q),K(k),V(v),A(mask),D(drop),M(m),S(sum),Y(y),E(empty);
    char fmt[]="SBH";
    uint64_t size=0;
    aclOpExecutor* exec=nullptr;
    auto rc=aclnnFlashAttentionScoreGetWorkspaceSize(Q.p,K.p,V.p,nullptr,D.p,nullptr,A.p,nullptr,
        1.,0.9,2147483647,2147483647,8,fmt,0,0,M.p,S.p,E.p,Y.p,&size,&exec);
    TORCH_CHECK(!rc,"Flash attention workspace error ",rc);
    auto tmp=at::empty({static_cast<int64_t>(size)},q.options().dtype(at::kByte));
    auto stream=c10_npu::getCurrentNPUStream().stream(true);
    rc=aclnnFlashAttentionScore(tmp.data_ptr(),size,exec,stream);
    TORCH_CHECK(!rc,"Flash attention error ",rc);
    return {y,m,sum};
}
std::tuple<T,T,T> grad(const T& q,const T& k,const T& v,const T& mask,const T& drop,const T& y,
                       const T& m,const T& sum,const T& dy){
    check(q,k,v,mask,drop);
    for(const auto& t:{y,m,sum,dy})
        TORCH_CHECK(t.device()==q.device() && t.scalar_type()==at::kFloat,"Mismatched saved attention tensors");
    TORCH_CHECK(dy.sizes()==q.sizes() && y.sizes()==q.sizes() && m.sizes()==sum.sizes() &&
        m.sizes()==at::IntArrayRef({q.size(1),8,q.size(0),8}),"Unexpected saved attention shape");
    auto dq=at::empty_like(q),dk=at::empty_like(k),dv=at::empty_like(v);
    auto empty=at::empty({0},q.options());
    View Q(q),K(k),V(v),A(mask),D(drop),M(m),S(sum),Y(y),G(dy),U(dq),W(dk),Z(dv),E(empty);
    char fmt[]="SBH";
    uint64_t size=0;
    aclOpExecutor* exec=nullptr;
    auto rc=aclnnFlashAttentionScoreGradGetWorkspaceSize(Q.p,K.p,V.p,G.p,nullptr,D.p,nullptr,A.p,M.p,S.p,
        nullptr,Y.p,nullptr,1.,0.9,2147483647,2147483647,8,fmt,0,0,U.p,W.p,Z.p,E.p,&size,&exec);
    TORCH_CHECK(!rc,"Flash attention gradient workspace error ",rc);
    auto tmp=at::empty({static_cast<int64_t>(size)},q.options().dtype(at::kByte));
    auto stream=c10_npu::getCurrentNPUStream().stream(true);
    rc=aclnnFlashAttentionScoreGrad(tmp.data_ptr(),size,exec,stream);
    TORCH_CHECK(!rc,"Flash attention gradient error ",rc);
    return {dq,dk,dv};
}
}
TORCH_LIBRARY_FRAGMENT(up_ascend_910b,m){
    m.def("encoder_mask(Tensor query) -> Tensor");
    m.impl("encoder_mask",c10::DispatchKey::PrivateUse1,TORCH_FN(encoder_mask));
    m.def("drop_attention(Tensor q,Tensor k,Tensor v,Tensor padding,Tensor drop) -> (Tensor, Tensor, Tensor)");
    m.def("drop_attention_grad(Tensor q,Tensor k,Tensor v,Tensor padding,Tensor drop,Tensor y,Tensor m,Tensor sum,Tensor dy) -> (Tensor, Tensor, Tensor)");
    m.impl("drop_attention",c10::DispatchKey::PrivateUse1,TORCH_FN(attn));
    m.impl("drop_attention_grad",c10::DispatchKey::PrivateUse1,TORCH_FN(grad));
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_host(_SOURCE, "encoder_dropout", pytorch=True)


class _MaskedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, padding, token):
        # FlashAttentionScore consumes one packed bit per head and QK pair.
        # Retain the original mask rather than re-generating it during backward.
        with torch.npu.device(q.device):
            mask, stream = token
            main = torch.npu.current_stream(q.device)
            main.wait_stream(stream)
            mask.record_stream(main)
            y, maximum, denominator = torch.ops.up_ascend_910b.drop_attention(
                q, k, v, padding, mask
            )
        ctx.save_for_backward(q, k, v, padding, mask, y, maximum, denominator)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        with torch.npu.device(grad.device):
            gradients = torch.ops.up_ascend_910b.drop_attention_grad(
                *ctx.saved_tensors, grad.contiguous()
            )
        return (*gradients, None, None)


@lru_cache(maxsize=8)
def _aux(device):
    return torch.npu.Stream(device=device)


def prepare(query, layer, need_weights):
    import torch_npu

    # Decide before drawing any random bits. Unsupported calls keep the
    # original path, with its original RNG state and dropout probability.
    if (
        need_weights
        or not layer.training
        or layer.dropout != 0.1
        or not torch.is_grad_enabled()
        or torch.npu.matmul.allow_hf32
        or torch.are_deterministic_algorithms_enabled()
        or not (query.requires_grad or layer.in_proj_weight.requires_grad)
        or query.shape[1:] != (8, 256)
        or layer.num_heads != 8
        or torch_npu.__version__.split("+")[0] != "2.7.1.post2"
        or getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
        or torch.npu.get_device_name(query.device) != "Ascend910B2C"
        or _build() is None
    ):
        return None
    with torch.npu.device(query.device):
        stream = _aux(query.device)
        with torch.npu.stream(stream):
            # CANN accepts the logical length directly, including odd token counts.
            # Only the final allocation is padded to a multiple of 128 bits.
            mask = torch.ops.up_ascend_910b.encoder_mask(query.detach())
    return (mask, stream)


def apply_dropout(q, k, v, padding, token):
    import torch_npu

    # SBH and the boolean padding mask must be plain when passed to aclnn.
    def plain(t):
        if torch_npu.get_npu_format(t) not in (0, 2):
            t = torch_npu.npu_format_cast(t, 2)
        return t.contiguous()

    return _MaskedAttention.apply(plain(q), plain(k), plain(v), plain(padding), token)
