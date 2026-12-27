"""Channel copies on the native NC1HWC0 tensors of YOLO26s AMP training."""

import ctypes
from functools import lru_cache, partial

import torch

from up.tasks.det.plugins.yolo26.models.blocks import C3k, C3k2, Concat
from up.tasks.det.plugins.yolo26.models.network import YOLO26Network

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t Width=16384;

template<int Mode>
__global__ __aicore__ void channels_tile(GM_ADDR a,GM_ADDR b,GM_ADDR z,uint32_t na,
                                        uint32_t nb,uint32_t batch) {
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT,2> q;
    pipe.InitBuffer(q,2,Width*sizeof(half));
    GlobalTensor<half> x,y,out;
    x.SetGlobalBuffer((__gm__ half*)a);
    y.SetGlobalBuffer((__gm__ half*)b);
    out.SetGlobalBuffer((__gm__ half*)z);
    const uint32_t first=Mode==2?0:(na+Width-1)/Width;
    const uint32_t count=first+(nb+Width-1)/Width;
    for(uint32_t i=GetBlockIdx();i<batch*count;i+=GetBlockNum()) {
        uint32_t n=i/count,k=i-n*count;
        bool right=k>=first;
        uint32_t pos=(right?k-first:k)*Width;
        uint32_t offset=n*(na+nb)+pos+(right?na:0);
        uint32_t size=right?nb:na;
        uint32_t part=n*size+pos;
        uint32_t length=size-pos<Width?size-pos:Width;
        auto tmp=q.AllocTensor<half>();
        if constexpr(Mode==0) {
            if(right)DataCopy(tmp,y[part],length);
            else DataCopy(tmp,x[part],length);
        } else {
            DataCopy(tmp,out[offset],length);
        }
        q.EnQue(tmp);
        auto t=q.DeQue<half>();
        if constexpr(Mode==0)DataCopy(out[offset],t,length);
        else if(right)DataCopy(y[part],t,length);
        else DataCopy(x[part],t,length);
        q.FreeTensor(t);
    }
}

extern "C" void channels(void* st,unsigned char* x,unsigned char* y,unsigned char* z,
    uint32_t first,uint32_t second,uint32_t batch,int op) {
    uint32_t blocks=((second+Width-1)/Width+(op==2?0:(first+Width-1)/Width))*batch;
    if (blocks>48)blocks=48;
    #define CALL(mode) channels_tile<mode><<<blocks,nullptr,st>>>(x,y,z,first,second,batch)
    if(op==0)CALL(0);
    else if(op==1)CALL(1);
    else CALL(2);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _SOURCE, "channels", [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 4
    )


def _blocked(t):
    if (
        t.ndim != 4
        or t.device.type != "npu"
        or t.dtype != torch.float16
        or not 0 < t.numel() < 2**30
        or t.size(1) % 16
        or not t.is_contiguous()
        or t.storage_offset()
    ):
        return False
    import torch_npu

    # Reject padded channels and views into wider internal storage.
    return (
        hasattr(torch_npu, "get_storage_size")
        and torch_npu.get_npu_format(t) == 3
        and torch_npu.get_storage_size(t) == t.numel()
        and torch.npu.get_device_name(t.device) == "Ascend910B2C"
    )


def _empty(t, channels):
    n, _, h, w = t.shape
    return torch.ops.npu.empty_with_format(
        [n, channels, h, w], dtype=t.dtype, device=t.device, acl_format=3
    )


def _copy(a, b, z, mode):
    batch = z.size(0)
    with torch.npu.device(z.device):
        _kernel()(
            active_stream(),
            a.data_ptr(),
            b.data_ptr(),
            z.data_ptr(),
            a.numel() // batch,
            b.numel() // batch,
            batch,
            mode,
        )


def _compatible(a, b):
    return (
        _blocked(a)
        and _blocked(b)
        and a.device == b.device
        and a.size(0) == b.size(0)
        and a.shape[2:] == b.shape[2:]
    )


class _Join(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.left = a.size(1)
        z = _empty(a, ctx.left + b.size(1))
        if not _blocked(z):
            return torch.cat((a, b), 1)
        _copy(a, b, z, 0)
        return z

    @staticmethod
    def backward(ctx, grad):
        sizes = ctx.left, grad.size(1) - ctx.left
        if not torch.is_grad_enabled() and _blocked(grad):
            a, b = (_empty(grad, n) for n in sizes)
            if _blocked(a) and _blocked(b):
                _copy(a, b, grad, 1)
                return a, b
        return grad.split(sizes, 1)


def _join(a, b):
    if _compatible(a, b):
        return _Join.apply(a, b)
    return torch.cat((a, b), 1)


class _Tail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        c = z.size(1) // 2
        tail = _empty(z, c)
        if not _blocked(tail):
            return z[:, c:]
        # Mode 2 only writes the second output.
        _copy(tail, tail, z, 2)
        return tail

    @staticmethod
    def backward(ctx, grad):
        return _join(torch.zeros_like(grad), grad)


def _training(m):
    return (
        m.training
        and torch.is_grad_enabled()
        and torch.is_autocast_enabled("npu")
        and not torch.are_deterministic_algorithms_enabled()
    )


def _c3k2(m, x):
    if not _training(m):
        return C3k2.forward(m, x)
    z = m.cv1(x)
    if _blocked(z) and z.size(1) % 32 == 0:
        # Keep both original halves together and read only the branch input.
        return m.cv2(_join(z, m.m[0](_Tail.apply(z))))
    a, b = z.chunk(2, dim=1)
    return m.cv2(torch.cat((a, b, m.m[0](b)), dim=1))


def _c3k(m, x):
    if not _training(m):
        return C3k.forward(m, x)
    return m.cv3(_join(m.m(m.cv1(x)), m.cv2(x)))


def _concat(m, tensors):
    if len(tensors) == 2 and _training(m):
        return _join(*tensors)
    return Concat.forward(m, tensors)


def optimize_channels(model):
    from up.tasks.det.plugins.yolo26.models.head import Detect

    from .yolo_attention import optimize_attention
    from .yolo_pool import optimize_pool
    from .yolo_scores import optimize_scores
    from .yolo_silu import optimize_silu

    for network in model.modules():
        if type(network) is not YOLO26Network or network.task != "detect":
            continue
        if not hasattr(torch.ops.npu, "empty_with_format") or _kernel() is None:
            return
        optimize_attention(network)
        optimize_pool(network)
        optimize_silu(network)
        for m in network.modules():
            if type(m) is C3k2 and len(m.m) == 1:
                m.forward = partial(_c3k2, m)
            elif type(m) is C3k:
                m.forward = partial(_c3k, m)
            elif type(m) is Concat:
                m.forward = partial(_concat, m)
            elif type(m) is Detect:
                optimize_scores(m)
