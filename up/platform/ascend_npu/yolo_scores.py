"""Pack 80 class scores per point directly from NC1HWC0 in the AMP detection head."""

import ctypes
from functools import lru_cache, partial

import torch

from up.tasks.det.plugins.yolo26.models.head import Detect

from .compiler import active_stream, compile_kernel
from .subsample import _plain_grid
from .yolo_channels import _blocked

_SCORE = r"""
#include "kernel_operator.h"
using namespace AscendC;
template<bool Back>
__global__ __aicore__ void score_tile(GM_ADDR p3,GM_ADDR p4,GM_ADDR p5,GM_ADDR y,GM_ADDR index,uint32_t n){
    // Each 200-point tile has five contiguous blocks of sixteen classes.
    // The three resolutions contain 32, 8 and 2 whole tiles per image.
    constexpr uint32_t tile=200,K=tile*80;
    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem,K*12);
    auto idx=mem.Get<uint32_t>();
    auto ar=idx[K].ReinterpretCast<half>();
    GlobalTensor<uint32_t> oi;
    oi.SetGlobalBuffer((__gm__ uint32_t*)index);
    DataCopy(idx,oi,K);
    GlobalTensor<half> flat,x;
    flat.SetGlobalBuffer((__gm__ half*)y);
    for(int i=0;i<2;i++)SetFlag<HardEvent::MTE3_MTE2>(i);
    uint32_t turn=0;
    for(uint32_t i=GetBlockIdx();i<42*n;i+=GetBlockNum()){
        uint32_t b=i/42,pos=(i%42)*tile;
        uint32_t size=pos<6400?6400:(pos<8000?1600:400);
        uint32_t loc=pos-(pos<6400?0:pos<8000?6400:8000);
        x.SetGlobalBuffer((__gm__ half*)(pos<6400?p3:pos<8000?p4:p5));
        const uint32_t base=b*size*80+loc*16;
        int id=turn++%2;
        auto a=ar[id*2*K],z=a[K];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        if constexpr(Back)DataCopy(a,flat[i*K],K);
        else{
            DataCopyParams take{5,tile,uint16_t(size-tile),0};
            DataCopy(a,x[base],take);
        }
        SetFlag<HardEvent::MTE2_V>(id);WaitFlag<HardEvent::MTE2_V>(id);
        Gather(z,a,idx,0,K);
        SetFlag<HardEvent::V_MTE3>(id);WaitFlag<HardEvent::V_MTE3>(id);
        if constexpr(Back){
            DataCopyParams give{5,tile,0,uint16_t(size-tile)};
            DataCopy(x[base],z,give);
        }else DataCopy(flat[i*K],z,K);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void score_head(void* st,unsigned char* a,unsigned char* b,unsigned char* c,unsigned char* dst,unsigned char* indices,unsigned n,unsigned back){
    if(!n||n>48)return;
    if(back)score_tile<true><<<48,nullptr,st>>>(a,b,c,dst,indices,n);
    else score_tile<false><<<48,nullptr,st>>>(a,b,c,dst,indices,n);
}
"""


@lru_cache(maxsize=1)
def _build():
    return compile_kernel(
        _SCORE, "score_head", [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 2
    )


_SIDES = (80, 40, 20)


@lru_cache(maxsize=16)
def _table(device, back):
    # Gather uses byte offsets. The reverse permutation unpacks gradients
    # into the same five channel blocks as the convolution outputs.
    shape = (200, 5, 16) if back else (5, 200, 16)
    a = (
        torch.arange(16000, dtype=torch.int32)
        .mul_(2)
        .view(shape)
        .transpose(0, 1)
        .contiguous()
        .flatten()
        .to(device)
    )
    if not _plain_grid(a):
        raise ValueError("Expected plain score offsets")
    return a


def _run(src, planar, back):
    with torch.npu.device(planar.device):
        _build()(
            active_stream(),
            *[v.data_ptr() for v in src],
            planar.data_ptr(),
            _table(planar.device, back).data_ptr(),
            len(planar),
            back,
        )


class _Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *values):
        out = values[0].new_empty((len(values[0]), 8400, 80))
        if not _plain_grid(out):
            raise RuntimeError("Expected plain detector scores")
        _run(values, out, 0)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        grad = grad.contiguous()
        out = [
            torch.ops.npu.empty_with_format(
                [len(grad), 80, d, d],
                dtype=grad.dtype,
                device=grad.device,
                acl_format=3,
            )
            for d in _SIDES
        ]
        if not _plain_grid(grad) or not all(_blocked(t) for t in out):
            return tuple(
                x.transpose(1, 2).contiguous().view(-1, 80, d, d)
                for x, d in zip(grad.split((6400, 1600, 400), dim=1), _SIDES)
            )
        _run(out, grad, 1)
        return tuple(out)


def _join(head, values):
    n = len(values[0])
    if (
        0 < n <= 48
        and len(values) == 3
        and all(
            x.shape == (n, 80, d, d) and x.device == values[0].device and _blocked(x)
            for x, d in zip(values, _SIDES)
        )
        and _build() is not None
    ):
        return _Scores.apply(*values).transpose(1, 2)
    return torch.cat([x.view(n, head.nc, -1) for x in values], dim=-1)


@lru_cache(maxsize=8)
def _streams(device):
    return tuple(torch.npu.Stream(device=device) for _ in range(5))


def _towers(head, features):
    # The one-to-one head reads detached features. Within either head each
    # level has its own weights and BatchNorm buffers. Keep the box and
    # class computations of a level together on one stream.
    device = features[0].device
    main = torch.npu.current_stream(device)
    branch = _streams(device)
    streams = (main, *branch)
    parts = []
    for stream in branch:
        stream.wait_stream(main)
    try:
        for offset, x, boxes, classes in (
            (0, features, head.cv2, head.cv3),
            (
                3,
                [item.detach() for item in features],
                head.one2one_cv2,
                head.one2one_cv3,
            ),
        ):
            box_parts = []
            class_parts = []
            for i, t in enumerate(x):
                stream = streams[offset + i]
                with torch.npu.stream(stream):
                    t.record_stream(stream)
                    b = boxes[i](t)
                    c = classes[i](t)
                    b.record_stream(main)
                    c.record_stream(main)
                    box_parts.append(b.view(len(b), 4, -1))
                    class_parts.append(c)
            parts.append((x, box_parts, class_parts))
    finally:
        for stream in branch:
            main.wait_stream(stream)
    return {
        name: dict(boxes=torch.cat(b, dim=-1), scores=_join(head, c), feats=x)
        for name, (x, b, c) in zip(("one2many", "one2one"), parts, strict=True)
    }


def _forward(head, features):
    if (
        not head.training
        or head.export
        or not torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or torch.jit.is_tracing()
        or not torch.is_autocast_enabled("npu")
        or not isinstance(features, (list, tuple))
        or len(features) != 3
        or not torch.is_tensor(features[0])
        or features[0].ndim != 4
        or not 0 < len(features[0]) <= 48
        or any(
            not torch.is_tensor(x)
            or x.shape != (len(features[0]), channels, d, d)
            or x.device != features[0].device
            or not _blocked(x)
            for x, channels, d in zip(features, (128, 256, 512), _SIDES, strict=True)
        )
        or any(
            not m.training
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            for m in head.modules()
        )
        or _build() is None
    ):
        return Detect.forward(head, features)
    with torch.npu.device(features[0].device):
        return _towers(head, features)


def optimize_scores(head):
    if (
        type(head) is Detect
        and getattr(head.forward, "__func__", None) is Detect.forward
        and getattr(head._predict, "__func__", None) is Detect._predict
        and head.nc == 80
        and head.nl == 3
    ):
        head.forward = partial(_forward, head)
