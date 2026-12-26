"""Convert planar training filters and their gradients directly to and from C8."""

import ctypes
from functools import lru_cache

import torch

from .compiler import active_stream, compile_kernel

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
template<int Kern,int Mode>
__global__ __aicore__ void filter_layout(GM_ADDR X,GM_ADDR Table,GM_ADDR Y,uint32_t ci,uint32_t co){
    // Keep the table plus two pairs of tiles within the 192 KiB vector buffer.
    constexpr uint32_t tile=Kern==1?64:32;
    constexpr uint32_t area=tile*tile*Kern;
    GlobalTensor<float> x,y;
    GlobalTensor<uint32_t> offsets;
    x.SetGlobalBuffer((__gm__ float*)X);
    y.SetGlobalBuffer((__gm__ float*)Y);
    offsets.SetGlobalBuffer((__gm__ uint32_t*)Table);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,area*5*4);
    auto u=ub.Get<float>();
    auto idx=ub.Get<uint32_t>()[area*4];
    DataCopy(idx,offsets,area);
    DataCopyParams flat{tile,tile*Kern/8,uint16_t((ci-tile)*Kern/8),0};
    DataCopyParams block{tile*Kern/8,tile,uint16_t(co-tile),0};
    DataCopyParams put{tile*Kern/8,tile,0,uint16_t((Mode==2?ci:co)-tile)};
    DataCopyParams restore{tile,tile*Kern/8,0,uint16_t((ci-tile)*Kern/8)};
    int tag=0;
    for (int i=0;i<2;++i)SetFlag<HardEvent::MTE3_MTE2>(i);
    for(uint32_t t=GetBlockIdx();t<ci/tile*(co/tile);t+=GetBlockNum()) {
        uint32_t first=t/(ci/tile)*tile, second=t%(ci/tile)*tile;
        // The input gradient uses swapped channel axes and a 180 degree spatial flip.
        uint32_t foff=(first*ci+second)*Kern;
        uint32_t boff=second*Kern*co+first*8;
        uint32_t toff=first*Kern*ci+second*8;
        int id=tag++%2;
        auto a=u[area*2*id], b=a[area];
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        if constexpr(Mode==1)DataCopy(a,x[boff],block);
        else DataCopy(a,x[foff],flat);
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
        Gather(b,a,idx,0,area);
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        if constexpr(Mode==1)DataCopy(y[foff],b,restore);
        else DataCopy(y[Mode==2?toff:boff],b,put);
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }
    for(int i=0;i<2;++i)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
extern "C" void filters(void* stream,unsigned char* x,unsigned char* lut,unsigned char* y,
                       unsigned c,unsigned o,unsigned k,unsigned mode) {
    unsigned blocks=(c/(k==1?64:32))*(o/(k==1?64:32));
    if(blocks>48)blocks=48;
    #define RUN(s,m) filter_layout<s,m><<<blocks,nullptr,stream>>>(x,lut,y,c,o)
    if(k==1){
        if(mode==0)RUN(1,0);
        if(mode==1)RUN(1,1);
        if(mode==2)RUN(1,2);
    }else{
        if(mode==0)RUN(9,0);
        if(mode==1)RUN(9,1);
        if(mode==2)RUN(9,2);
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return compile_kernel(
        _SOURCE, "filters", [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 4
    )


@lru_cache(maxsize=32)
def _table(device, stream, size, mode):
    # The cache entry owns the NPU allocation on the stream that reads it.
    tile = 64 if size == 1 else 32
    indices = torch.arange(tile * tile * size**2, dtype=torch.int32, device="cpu")
    indices = indices.view(tile, tile, size, size)
    if mode == 2:
        indices = indices.transpose(0, 1).flip((2, 3)).contiguous()
    indices = (
        indices.view(tile, tile // 8, 8, size * size).permute(1, 3, 0, 2).reshape(-1)
    )
    if mode == 1:
        indices = indices.argsort().int()
    return (indices * 4).to(device)


def reorder(tensor, shape, mode):
    """Pack OIHW (0), restore a gradient (1), or pack for convolution dx (2)."""
    out, channels, size, width = shape
    # Small planar copies already fit the native transpose fast path.
    if tensor.numel() < (16384 if mode == 2 else 524288):
        return None
    if (
        size not in (1, 3)
        or size != width
        or channels not in (64, 128, 256, 512, 1024, 2048)
        or out not in (64, 128, 256, 512, 1024, 2048)
        or tensor.dtype != torch.float32
        or tensor.device.type != "npu"
        or tensor.numel() != out * channels * size**2
        or tensor.storage_offset()
        or not tensor.is_contiguous()
        or torch.is_grad_enabled()
        or mode not in (0, 1, 2)
        or torch.npu.get_device_name(tensor.device) != "Ascend910B2C"
    ):
        return None

    import torch_npu

    if (
        torch_npu.get_npu_format(tensor) not in (0, 2)
        or not hasattr(torch_npu, "get_storage_size")
        or torch_npu.get_storage_size(tensor) != tensor.numel()
    ):
        return None
    launch = _kernel()
    if launch is None:
        return None
    if mode == 1:
        layout = shape
    elif mode == 0:
        layout = (channels // 8 * size * size, out // 16, 16, 8)
    else:
        layout = (out // 8 * size * size, channels // 16, 16, 8)
    with torch.npu.device(tensor.device):
        stream = active_stream()
        table = _table(tensor.device, stream, size, mode)
        result = tensor.new_empty(layout)
        launch(
            active_stream(),
            tensor.data_ptr(),
            table.data_ptr(),
            result.data_ptr(),
            channels,
            out,
            size,
            mode,
        )
    return result
