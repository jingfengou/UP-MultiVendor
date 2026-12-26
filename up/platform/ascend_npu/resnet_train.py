"""FP32 ResNet training on Ascend with CANN's fused BatchNorm backward."""

from functools import lru_cache, partial

import torch
from torch import nn

from up.models.backbones.resnet import ResNet

from .compiler import compile_host
from .resnet_residual import optimize_residuals

_SOURCE = r"""
#include <ATen/ATen.h>
#include <torch/library.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_fast_batch_norm_backward.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace {
using Tensor=at::Tensor;
struct Descriptor {
    aclTensor* view;
    explicit Descriptor(const Tensor& t) {
        TORCH_CHECK(t.device().type()==c10::DeviceType::PrivateUse1 && t.is_contiguous() &&
                    t.scalar_type()==at::kFloat,"Expected contiguous FP32 on NPU");
        auto layout=t.dim()==4 ? ACL_FORMAT_NCHW : ACL_FORMAT_ND;
        view=aclCreateTensor(t.sizes().data(),t.dim(),ACL_FLOAT,t.strides().data(),
                             0,layout,t.sizes().data(),t.dim(),t.data_ptr());
        TORCH_CHECK(view,"CANN could not describe a BatchNorm tensor");
    }
    ~Descriptor(){aclDestroyTensor(view);}
};

std::tuple<Tensor,Tensor,Tensor> backward(
    const Tensor& dy,const Tensor& x,const Tensor& weight,
    const Tensor& running_mean,const Tensor& running_var,
    const Tensor& mean,const Tensor& invstd,double eps) {
    TORCH_CHECK(x.dim()==4 && x.sizes()==dy.sizes(),"Expected matching NCHW gradients");
    for (const auto& t : {dy,weight,running_mean,running_var,mean,invstd}) {
        TORCH_CHECK(t.device()==x.device(),"BatchNorm inputs must share a device");
    }
    for (const auto& t : {weight,running_mean,running_var,mean,invstd}) {
        TORCH_CHECK(t.dim()==1 && t.numel()==x.size(1),"Unexpected channel count");
    }
    auto dx=at::empty_like(x),dw=at::empty_like(weight),db=at::empty_like(weight);
    Descriptor g(dy),in(x),w(weight),rm(running_mean),rv(running_var),m(mean),s(invstd);
    Descriptor X(dx),W(dw),B(db);
    const bool all[]={true,true,true};
    auto mask=aclCreateBoolArray(all,3);
    TORCH_CHECK(mask,"CANN could not create a BatchNorm gradient mask");
    uint64_t bytes=0;
    aclOpExecutor* op=nullptr;
    auto rc=aclnnFastBatchNormBackwardGetWorkspaceSize(
        g.view,in.view,w.view,rm.view,rv.view,m.view,s.view,true,eps,mask,1,
        X.view,W.view,B.view,&bytes,&op);
    aclDestroyBoolArray(mask);
    TORCH_CHECK(rc==0,"CANN BatchNorm backward workspace failed: ",rc);
    auto tmp=at::empty({static_cast<int64_t>(bytes)},x.options().dtype(at::kByte));
    auto stream=c10_npu::getCurrentNPUStream().stream(true);
    rc=aclnnFastBatchNormBackward(tmp.data_ptr(),bytes,op,stream);
    TORCH_CHECK(rc==0,"CANN BatchNorm backward failed: ",rc);
    return {dx,dw,db};
}
}

TORCH_LIBRARY_FRAGMENT(up_ascend_910b,m) {
    m.def("bn_grad(Tensor dy, Tensor x, Tensor scale, Tensor running_mean, Tensor running_var, "
          "Tensor mean, Tensor invstd, float eps) -> (Tensor, Tensor, Tensor)");
    m.impl("bn_grad",c10::DispatchKey::PrivateUse1,TORCH_FN(backward));
}
"""


@lru_cache(maxsize=1)
def build_bn():
    return compile_host(_SOURCE, "batch_norm", pytorch=True)


class _BatchNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, running_mean, running_var, momentum, eps):
        out, mean, invstd = torch.ops.aten.native_batch_norm(
            x, weight, bias, running_mean, running_var, True, momentum, eps
        )
        ctx.save_for_backward(x, weight, running_mean, running_var, mean, invstd)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        with torch.npu.device(grad.device):
            dx, dw, db = torch.ops.up_ascend_910b.bn_grad(
                grad.contiguous(), *ctx.saved_tensors, ctx.eps
            )
        return dx, dw, db, None, None, None, None


def _forward(bn, input):
    if (
        not bn.training
        or input.device.type != "npu"
        or not torch.is_grad_enabled()
        or input.dtype != torch.float32
        or input.ndim != 4
        or not input.is_contiguous()
        or bn.weight.dtype != input.dtype
        or input.numel() == 0
        or input.numel() // input.shape[1] <= 1
        or torch.is_autocast_enabled("npu")
        or torch.are_deterministic_algorithms_enabled()
    ):
        return nn.BatchNorm2d.forward(bn, input)
    # The CANN setting is write-only. Guard the tensor layout itself.
    import torch_npu

    if torch_npu.get_npu_format(input) not in (0, 2):  # NCHW or ND
        return nn.BatchNorm2d.forward(bn, input)
    bn.num_batches_tracked.add_(1)
    return _BatchNorm.apply(
        input, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.momentum, bn.eps
    )


def optimize_resnet_training(model):
    from .resnet_packed_train import optimize_final_stages

    for trunk in model.modules():
        if not isinstance(trunk, ResNet) or list(trunk.out_layers) != [4]:
            continue
        if build_bn() is None:
            return
        optimize_residuals(trunk)
        for layer in trunk.modules():
            if (
                type(layer) is nn.BatchNorm2d
                and layer.affine
                and layer.track_running_stats
                and layer.momentum is not None
            ):
                layer.forward = partial(_forward, layer)
        optimize_final_stages(trunk)
