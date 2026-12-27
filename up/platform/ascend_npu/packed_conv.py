"""Keep FP32 feature maps in the 910B2C eight-channel convolution layout."""

import ctypes
from functools import lru_cache, partial

import torch
from torch.nn import functional as F

from .compiler import _get_stream, active_stream, compile_host
from .cube_conv import convolve
from .filter_layout import reorder

_SOURCE = r"""
#include <acl/acl.h>
#include <opdev/make_op_executor.h>
#include <opdev/op_dfx.h>
#include <initializer_list>
#include <stdexcept>

namespace up_packed {
using namespace op;
using Dims = std::initializer_list<int64_t>;
OP_TYPE_REGISTER(BNInfer);
OP_TYPE_REGISTER(Conv2D);
OP_TYPE_REGISTER(Conv2DBackpropInput);
OP_TYPE_REGISTER(Conv2DBackpropFilter);

// CANN subformat 1 denotes eight FP32 lanes, stored in one 32-byte block.
struct Tensor {
    aclTensor* view = nullptr;
    Tensor(void* ptr, Dims shape, Dims storage = {}, aclFormat format = ACL_FORMAT_ND) {
        if (!ptr) return;
        int64_t stride[4], elements = 1;
        for (int i = shape.size() - 1; i >= 0; --i) {
            stride[i] = elements;
            elements *= shape.begin()[i];
        }
        const auto original = shape.size() == 4 ? ACL_FORMAT_NCHW : ACL_FORMAT_ND;
        if (!storage.size()) storage = shape;
        view = aclCreateTensor(shape.begin(), shape.size(), ACL_FLOAT, stride, 0, original,
                               storage.begin(), storage.size(), ptr);
        if (!view) throw std::runtime_error("CANN descriptor");
        if (format != ACL_FORMAT_ND) {
            view->SetStorageFormat(static_cast<op::Format>(format | (1 << 8)));
            view->SetOriginalFormat(static_cast<op::Format>(original));
            view->SetViewFormat(static_cast<op::Format>(original));
            op::Shape logical, physical;
            for (auto d : shape) logical.AppendDim(d);
            for (auto d : storage) physical.AppendDim(d);
            view->SetOriginalShape(logical);
            view->SetStorageShape(physical);
        }
    }
    ~Tensor() { if (view) aclDestroyTensor(view); }
};

extern "C" int64_t packed_conv(void* stream, void* x, void* weight, void* bias, void* y,
                               void* dx, void* dw, void* scratch, uint64_t capacity,
                               int n, int c, int h, int w, int o, int k, int s, int p, int hf32) {
    try {
        const int oh = (h + 2*p - k) / s + 1;
        const int ow = (w + 2*p - k) / s + 1;
        const Dims input{n, c, h, w}, filter{o, c, k, k};
        const Dims blocked{n, (c+7)/8, h, w, 8}, fractal{(c+7)/8*k*k, o/16, 16, 8};
        Tensor X(x, input, blocked, ACL_FORMAT_NC1HWC0);
        Tensor W(weight, filter, fractal, ACL_FORMAT_FRACTAL_Z);
        Tensor B(bias, {o});
        Tensor Y(y, {n,o,oh,ow}, {n,o/8,oh,ow,8}, ACL_FORMAT_NC1HWC0);
        Tensor dX(dx, input, blocked, ACL_FORMAT_NC1HWC0);
        Tensor dW(dw, filter, fractal, ACL_FORMAT_FRACTAL_Z);
        auto execution = CREATE_EXECUTOR();
        auto executor = execution.get();
        if (!executor) return -1;
        auto array = [executor](Dims dims) {
            return executor->AllocIntArray(dims.begin(), dims.size());
        };
        auto shape = [executor](Dims dims) {
            auto t = executor->AllocHostTensor(dims.begin(), dims.size(), op::DataType::DT_INT32);
            if (!t) throw std::runtime_error("CANN shape tensor");
            constexpr auto fmt = static_cast<op::Format>(ACL_FORMAT_NCHW);
            t->SetStorageFormat(fmt);
            t->SetOriginalFormat(fmt);
            t->SetViewFormat(fmt);
            return t;
        };
        auto stride = array({1,1,s,s}), pad = array({p,p,p,p}), dil = array({1,1,1,1});
        int64_t groups = 1, offset = 0;
        const char* layout = "NCHW";
        auto precision = hf32 ? OpImplMode::IMPL_MODE_ENABLE_HI_FLOAT32_EXECUTION
                              : OpImplMode::IMPL_MODE_ENABLE_FLOAT32_EXECUTION;
        auto mode = static_cast<op::OpExecMode>(hf32);
        int rc = 0;
        if (!dx && !dw) {
            aclTensor* empty = nullptr;
            rc = ADD_TO_LAUNCHER_LIST_AICORE(Conv2D,
                OP_INPUT(X.view, W.view, B.view, empty), OP_OUTPUT(Y.view),
                OP_ATTR(stride, pad, dil, groups, layout, offset), OP_OPTION(precision), OP_MODE(mode));
        }
        if (dx) {
            auto sizes = shape(input);
            rc = ADD_TO_LAUNCHER_LIST_AICORE(Conv2DBackpropInput,
                OP_INPUT(sizes, W.view, Y.view), OP_OUTPUT(dX.view),
                OP_ATTR(stride, pad, dil, groups, layout), OP_OPTION(precision), OP_MODE(mode));
        }
        if (dw && !rc) {
            auto sizes = shape(filter);
            rc = ADD_TO_LAUNCHER_LIST_AICORE(Conv2DBackpropFilter,
                OP_INPUT(X.view, sizes, Y.view), OP_OUTPUT(dW.view),
                OP_ATTR(stride, pad, dil, groups, layout), OP_OPTION(precision), OP_MODE(mode));
        }
        if (rc) return -rc;
        const auto bytes = executor->GetWorkspaceSize();
        if (bytes > capacity) return bytes;
        aclOpExecutor* op = nullptr;
        execution.ReleaseTo(&op);
        return -static_cast<int64_t>(CommonOpExecutorRun(scratch, bytes, op, stream));
    } catch (const std::exception&) {
        return -2;
    }
}
extern "C" int64_t fixed_stats(void* stream, void* x, void* y, void* gamma, void* beta,
                                void* mean, void* var, void* scratch, uint64_t capacity,
                                int n, int c, int h, int w, float eps) {
    try {
        const auto fmt = ACL_FORMAT_NC1HWC0;
        const Dims im{n,c,h,w}, in{n,c/8,h,w,8}, channels{1,c,1,1}, stat{1,c/8,1,1,8};
        Tensor X(x, im, in, fmt), Y(y, im, in, fmt);
        Tensor G(gamma, channels, stat, fmt), B(beta, channels, stat, fmt);
        Tensor M(mean, channels, stat, fmt), V(var, channels, stat, fmt);
        auto execution = CREATE_EXECUTOR();
        auto executor = execution.get();
        if (!executor) return -1;
        int rc = ADD_TO_LAUNCHER_LIST_AICORE(BNInfer,
            OP_INPUT(X.view, G.view, B.view, M.view, V.view), OP_OUTPUT(Y.view), OP_ATTR(eps));
        if (rc) return -rc;
        const auto bytes = executor->GetWorkspaceSize();
        if (bytes > capacity) return bytes;
        aclOpExecutor* op = nullptr;
        execution.ReleaseTo(&op);
        return -static_cast<int64_t>(CommonOpExecutorRun(scratch, bytes, op, stream));
    } catch (const std::exception&) {
        return -2;
    }
}
}
"""


@lru_cache(maxsize=1)
def _library():
    return compile_host(_SOURCE, "packed_conv", opdev=True)


@lru_cache(maxsize=1)
def build_stats():
    lib = _library()
    if lib is None or not _get_stream():
        return None
    fn = lib.fixed_stats
    fn.argtypes = (
        [ctypes.c_void_p] * 8
        + [ctypes.c_uint64]
        + [ctypes.c_int] * 4
        + [ctypes.c_float]
    )
    fn.restype = ctypes.c_int64
    return fn


@lru_cache(maxsize=1)
def build_conv():
    lib = _library()
    if lib is None or not _get_stream():
        return None
    fn = lib.packed_conv
    fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint64] + [ctypes.c_int] * 9
    fn.restype = ctypes.c_int64
    return fn


def pack(x):
    n, c, h, w = x.shape
    if c % 8:
        x = F.pad(x, (0, 0, 0, 0, 0, 8 - c % 8))
    return x.reshape(n, -1, 8, h, w).permute(0, 1, 3, 4, 2).contiguous()


def unpack(x):
    n, c, h, w, _ = x.shape
    return x.permute(0, 1, 4, 2, 3).contiguous().view(n, c * 8, h, w)


def pack_weight(weight):
    o, c, k, _ = weight.shape
    if c % 8:
        weight = F.pad(weight, (0, 0, 0, 0, 0, 8 - c % 8))
    return (
        weight.view(o // 16, 16, -1, 8, k, k)
        .permute(2, 4, 5, 0, 1, 3)
        .contiguous()
        .view(-1, o // 16, 16, 8)
    )


def _launch(
    x,
    weight,
    bias,
    y,
    shape,
    dx=None,
    dw=None,
    *,
    hf32=False,
    relu=False,
    residual=None,
    right=None,
    native=False,
):
    if dx is None and dw is None:
        if not native and convolve(
            x,
            weight,
            bias,
            y,
            shape,
            hf32=hf32,
            relu=relu,
            residual=residual,
            right=right,
        ):
            return
        if hf32 or residual is not None:
            # The fallback executor need not honor HF32 for blocked tensors.
            raise ValueError("No native HF32 tile for this filter")
    launch = build_conv()
    if launch is None:
        raise RuntimeError("CANN operator executor unavailable")
    args = [active_stream()] + [
        t.data_ptr() if t is not None else 0 for t in (x, weight, bias, y, dx, dw)
    ]
    status = launch(*args, None, 0, *shape, int(hf32))
    if status > 0:
        workspace = x.new_empty((status,), dtype=torch.uint8)
        status = launch(*args, workspace.data_ptr(), status, *shape, int(hf32))
    if status:
        raise RuntimeError(f"CANN packed convolution {shape} failed ({status})")
    if relu:
        y.relu_()


def _conv(x, weight, bias, spec, *, hf32=False, relu=False, residual=None):
    c, o, k, s, p = spec
    right = None
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and hf32 and k == s == 1 and x[0].size(1) % 2 == 0:
            x, right = x
        else:
            x = torch.cat(x, 1)
    if k == 1 and s == 2:
        # Only even positions contribute to an unpadded 1x1 projection.
        x = x[:, :, ::2, ::2, :].contiguous()
        s = 1
    n, groups, h, w, lanes = x.shape
    if (
        lanes != 8
        or (groups + (right.size(1) if right is not None else 0)) != (c + 7) // 8
        or (not hf32 and not x.is_contiguous())
        or x.dtype != torch.float32
        or x.device != weight.device
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("Incompatible CANN activation layout")
    y = x.new_empty((n, o // 8, (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1, 8))
    _launch(
        x,
        weight,
        bias,
        y,
        (n, c, h, w, o, k, s, p),
        hf32=hf32,
        relu=relu,
        residual=residual,
        right=right,
    )
    return y


def bake(module, hf32=False, *, relu=False):
    import torch_npu

    weight = module.weight
    bias = module.bias
    if isinstance(module.forward, partial):
        weight = module.forward.keywords["weight"]
        bias = module.forward.keywords["bias"]
    o, c, k, r = weight.shape
    if not (
        bias is not None
        and bias.is_contiguous()
        and bias.dtype == weight.dtype
        and bias.shape == (o,)
        and weight.device.type == "npu"
        and bias.device == weight.device
        and k in (1, 3, 7)
        and module.stride[0] in (1, 2)
        and module.padding[0] == k // 2
        and o % 16 == 0
        and (c == 3 or c % 8 == 0)
        and k == r
        and module.groups == 1
        and module.dilation == (1, 1)
        and module.padding_mode == "zeros"
        and module.padding[0] == module.padding[1]
        and module.stride[0] == module.stride[1]
        and weight.dtype == torch.float32
        and weight.is_contiguous()
        and torch_npu.get_npu_format(weight) in (0, 2)
        and torch_npu.get_npu_format(bias) in (0, 2)
    ):
        raise ValueError("Unsupported packed filter")
    spec = c, o, k, module.stride[0], module.padding[0]
    return partial(
        _conv, weight=pack_weight(weight), bias=bias, spec=spec, hf32=hf32, relu=relu
    )


def training_filter(weight, *, transpose=False):
    blocked = reorder(weight, weight.shape, 2 if transpose else 0)
    if blocked is not None:
        return blocked
    if transpose:
        weight = weight.transpose(0, 1)
        if weight.size(2) == 3:
            weight = weight.flip(2, 3)
        weight = weight.contiguous()
    return pack_weight(weight)


def restore_filter(blocked, weight):
    grad = reorder(blocked, weight.shape, 1)
    if grad is not None:
        return grad
    o, c, k, _ = weight.shape
    return (
        blocked.view(c // 8, k, k, o // 16, 16, 8)
        .permute(3, 4, 0, 5, 1, 2)
        .reshape_as(weight)
    )


class Packed(torch.autograd.Function):
    """C8 activations, original OIHW parameters, and FP32 gradient accumulation."""

    @staticmethod
    def forward(ctx, x, weight, stride, padding, bias=None):
        o, c, k, _ = weight.shape
        if (
            weight.dtype != torch.float32
            or weight.device != x.device
            or not weight.is_contiguous()
        ):
            raise ValueError("Expected a planar FP32 convolution filter")
        ctx.shape = (len(x), c, x.size(2), x.size(3), o, k, stride, padding)
        blocked = training_filter(weight)
        ctx.save_for_backward(x, weight, blocked)
        if bias is not None:
            if (
                bias.shape != (o,)
                or bias.device != x.device
                or bias.dtype != x.dtype
                or not bias.is_contiguous()
            ):
                raise ValueError("Expected a contiguous FP32 bias")
            if k == 3:
                # CANN has a faster large-area spatial filter for the 256-channel RPN.
                if (c, o, stride, padding) != (256, 256, 1, 1):
                    raise ValueError("Unexpected RPN filter")
                out = torch.empty_like(x)
                # Full 32- and 64-pixel levels fit the spatial tile. Leave
                # large maps, tiny levels and partial batches on native CANN.
                use_tile = (
                    len(x) == 16 and x.size(2) == x.size(3) and x.size(2) in (32, 64)
                )
                _launch(x, blocked, bias, out, ctx.shape, native=not use_tile)
                return out
        return _conv(x, blocked, bias, (c, o, k, stride, padding))

    @staticmethod
    def backward(ctx, grad):
        x, weight, blocked = ctx.saved_tensors
        _, c, _, _, o, k, _, _ = ctx.shape
        g = grad.contiguous()
        want_input, want_weight = ctx.needs_input_grad[:2]
        dx = torch.empty_like(x) if want_input and k != 1 else None
        dw = torch.empty_like(blocked) if want_weight else None
        if dx is not None or dw is not None:
            _launch(x, blocked, None, g, ctx.shape, dx, dw)
        if want_input and k == 1:
            # Strided projections are sampled before entering this function.
            transposed = training_filter(weight, transpose=True)
            dx = _conv(g, transposed, None, (o, c, 1, 1, 0))
        if dw is not None:
            dw = restore_filter(dw, weight)
        if len(ctx.needs_input_grad) == 5:
            db = g.sum((0, 2, 3)).flatten() if ctx.needs_input_grad[4] else None
            return dx, dw, None, None, db
        return dx, dw, None, None
