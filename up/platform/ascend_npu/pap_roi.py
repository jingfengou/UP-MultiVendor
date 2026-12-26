"""Tiled 7x7 aligned PAP RoI pooling on Ascend 910B2C."""

import ctypes
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .compiler import active_stream, compile_kernel
from .native_ops import NativeOps

_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr int C=256,U=7,R=U*C;
template <HardEvent E>
__aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline int grid(float v) {
    if (v<=0.0f)return 0;
    int i=(int)v;
    return i+(v>float(i));
}
// CANN builds the forward sampling vector in groups of 128 locations.
// Backward evaluates the coordinates directly from the sample index.
template<bool Back>
__aicore__ inline float sample(float start, int pos, float step){
    if constexpr(Back) {
        return start+step*(float(pos)+0.5f);
    }
    int shift=pos&~127;
    float first=(start+step*float(shift)) + 0.5f*step;
    return first+step*float(pos-shift);
}
__aicore__ inline int point(float& v,int hi) {
    if (v<0.0f)v=0.0f;
    if(v>=float(hi-1))v=float(hi-1);
    return v>=float(hi-1)?hi-2:int(v);
}
}
// One block owns a region. Keep all 49 output vectors local and
// accumulate overlapping feature gradients with device atomics.
// Alternate pixel buffers so the next row can load during interpolation.
template<bool Back, bool Planar>
__global__ __aicore__ void pap_roi_pipe(GM_ADDR xx,GM_ADDR rr,GM_ADDR yy, GM_ADDR lut,int batch,
                                             int h,int w,float scale) {
    const int box=GetBlockIdx();
    GlobalTensor<float> input,table,result;
    input.SetGlobalBuffer((__gm__ float*)xx);
    table.SetGlobalBuffer((__gm__ float*)rr+box*8);
    result.SetGlobalBuffer((__gm__ float*)yy+box*U*R);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,((Planar?2:1)*U*R+8*R+8)*4);
    auto row=storage.Get<float>();
    auto both=row[U*R];
    auto tmp=both[8*R];
    auto roi=tmp[Planar?U*R:0];
    GlobalTensor<uint32_t> map;
    if constexpr(Planar)map.SetGlobalBuffer((__gm__ uint32_t*)lut);
    auto offsets=both.ReinterpretCast<uint32_t>();
    DataCopy(roi,table,8);
    // The double buffer is free before and after interpolation, so reuse
    // it for the transpose offsets. A training RoI never needs a GM copy.
    if constexpr(Back) {
        DataCopy(tmp,result,U*R);
        DataCopy(offsets,map,U*R);
        fence<HardEvent::MTE2_V>();
        Gather(row,tmp,offsets,0,U*R);
        fence<HardEvent::V_MTE2>();
    }
    else Duplicate(row,0.0f,U*R);
    fence<HardEvent::MTE2_S>();
    const int image=int(roi.GetValue(0));
    const float xs=roi.GetValue(1)*scale-0.5f,ys=roi.GetValue(2)*scale-0.5f;
    const float xe=roi.GetValue(3)*scale-0.5f,ye=roi.GetValue(4)*scale-0.5f;
    const float bw=(xe-xs)*(1.0f/7.0f);
    const float bh=(ye-ys)*(1.0f/7.0f);
    int gw=grid(bw),gh=grid(bh);
    if(image<0 || image>=batch || gw<=0 || gh<=0 || gw>w || gh>h){
        if constexpr(!Back) {
            fence<HardEvent::V_MTE3>();
            DataCopy(result,row,U*R);
        }
        return;
    }
    const float inv=1.0f/(gw*gh);
    const float stepX=bw/float(gw),stepY=bh/float(gh);
    if constexpr(Back){
        fence<HardEvent::MTE2_V>();
        SetAtomicAdd<float>();
    }
    for(int i=0;i<2;++i){
        if constexpr(Back)SetFlag<HardEvent::MTE3_V>(i);
        else SetFlag<HardEvent::V_MTE2>(i);
    }
    unsigned round=0;
    for(int ix=0;ix<gw;++ix){
        int lx[U];float fx[U];
        for (int x=0;x<U;++x) {
            float xx0=sample<Back>(xs,x*gw+ix,stepX);
            lx[x]=point(xx0,w);
            fx[x]=xx0-float(lx[x]);
        }
        for(int py=0;py<U;++py)for(int iy=0;iy<gh;++iy) {
            float yy0=sample<Back>(ys,py*gh+iy,stepY);
            int lo=point(yy0,h);
            float fy=yy0-float(lo);
            int start=(image*h+lo)*w;
            int id=round++%2;
            auto pix=both[id*4*R];
            if constexpr(Back)WaitFlag<HardEvent::MTE3_V>(id);
            else {
                WaitFlag<HardEvent::V_MTE2>(id);
                for(int q=0;q<U;++q) {
                    const auto pos=start+lx[q];
                    DataCopy(pix[q*2*C],input[pos*C],2*C);
                    DataCopy(pix[2*R+q*2*C],input[(pos+w)*C],2*C);
                }
                SetFlag<HardEvent::MTE2_V>(id);
                WaitFlag<HardEvent::MTE2_V>(id);
            }
            for(int q=0;q<U;++q){
                const float l=1.0f-fx[q],r=fx[q],t=1.0f-fy;
                auto dst=row[py*R+q*C];
                auto a=pix[q*2*C];
                auto b=pix[2*R+q*2*C];
                if constexpr(Back){
                    Muls(a,dst,l*t*inv,C);
                    Muls(a[C],dst,r*t*inv,C);
                    Muls(b,dst,l*fy*inv,C);
                    Muls(b[C],dst,r*fy*inv,C);
                } else {
                    Axpy(dst,a,l*t,C);
                    Axpy(dst,a[C],r*t,C);
                    Axpy(dst,b,l*fy,C);
                    Axpy(dst,b[C],r*fy,C);
                }
            }
            if constexpr(Back){
                SetFlag<HardEvent::V_MTE3>(id);
                WaitFlag<HardEvent::V_MTE3>(id);
                for(int q=0;q<U;++q){
                    const auto pos=start+lx[q];
                    DataCopy(input[pos*C],pix[q*2*C],2*C);
                    DataCopy(input[(pos+w)*C],pix[2*R+q*2*C],2*C);
                }
                SetFlag<HardEvent::MTE3_V>(id);
            }else{
                SetFlag<HardEvent::V_MTE2>(id);
            }
        }
    }
    for(int i=0;i<2;++i){
        if constexpr(Back)WaitFlag<HardEvent::MTE3_V>(i);
        else WaitFlag<HardEvent::V_MTE2>(i);
    }
    if constexpr(Back){
        SetAtomicNone();
    } else if constexpr(Planar) {
        fence<HardEvent::V_MTE2>();
        DataCopy(offsets,map,U*R);
        Muls(row,row,inv,U*R);
        fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Gather(tmp,row,offsets,0,U*R);
        fence<HardEvent::V_MTE3>();
        DataCopy(result,tmp,U*R);
    } else {
        Muls(row,row,inv,U*R);
        fence<HardEvent::V_MTE3>();
        DataCopy(result,row,U*R);
    }
}
extern "C" void roi_tile(void* st,unsigned char* x,unsigned char* boxes,unsigned char* out, unsigned char* lut,
                         int batch,int height,int width,int n,float scale,int backward) {
    if(backward)pap_roi_pipe<true,true><<<n,nullptr,st>>>(x,boxes,out,lut,batch,height,width,scale);
    else if(lut)pap_roi_pipe<false,true><<<n,nullptr,st>>>(x,boxes,out,lut,batch,height,width,scale);
    else pap_roi_pipe<false,false><<<n,nullptr,st>>>(x,boxes,out,lut,batch,height,width,scale);
}
"""


@lru_cache(maxsize=1)
def build_roi():
    return compile_kernel(
        _SOURCE,
        "roi_tile",
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int],
    )


def _run(x, boxes, y, scale, backward):
    # Gather addresses are byte offsets into one 7 x 7 x 256 tile.
    planar = y.size(1) == 256
    offsets = None
    if planar:
        rows, cols = (256, 49) if backward else (49, 256)
        positions = torch.arange(256 * 49, device=x.device, dtype=torch.int32)
        offsets = positions.mul_(4).view(rows, cols).t().contiguous()
    batch, height, width, _ = x.shape
    with torch.npu.device(x.device):
        build_roi()(
            active_stream(),
            x.data_ptr(),
            boxes.data_ptr(),
            y.data_ptr(),
            offsets.data_ptr() if planar else None,
            batch,
            height,
            width,
            len(boxes),
            scale,
            backward,
        )


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, boxes, scale):
        # Keep the 256 channels at every point contiguous for the vector unit.
        x = features.permute(0, 2, 3, 1).contiguous()
        table = F.pad(boxes, (0, 3))
        ctx.save_for_backward(table)
        ctx.shape = x.shape
        ctx.channels_last = features.is_contiguous(memory_format=torch.channels_last)
        ctx.scale = scale
        if features.requires_grad:
            y = x.new_empty((len(table), 256, 7, 7))
            _run(x, table, y, scale, 0)
            return y
        y = x.new_empty((len(table), 7, 7, 256))
        _run(x, table, y, scale, 0)
        return y.permute(0, 3, 1, 2).contiguous()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (table,) = ctx.saved_tensors
        dx = grad.new_zeros(ctx.shape)
        _run(dx, table, grad.contiguous(), ctx.scale, 1)
        grad_input = dx.permute(0, 3, 1, 2)
        return grad_input if ctx.channels_last else grad_input.contiguous(), None, None


def roi_align(
    features,
    rois,
    pooled_h,
    pooled_w,
    spatial_scale,
    sampling_ratio,
    pooled_mode,
    *,
    aligned,
):
    if (
        aligned
        and (pooled_h, pooled_w, sampling_ratio, pooled_mode) == (7, 7, 0, "AVG")
        and features.device.type == "npu"
        and features.dtype == torch.float32
        and features.ndim == 4
        and features.size(1) == 256
        and min(features.shape[-2:]) >= 2
        and 0 < features.numel() < 2**31
        and rois.ndim == 2
        and rois.shape[1] == 5
        and 128 <= len(rois) <= 65535
        and spatial_scale in (1 / 4, 1 / 8, 1 / 16, 1 / 32)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        import torch_npu

        boxes = rois.detach().to(features).contiguous()
        # CANN uses a separate boundary path for degenerate or unclipped boxes.
        batch, left, top, right, bottom = boxes.unbind(1)
        valid = (
            (batch >= 0)
            & (batch < features.size(0))
            & (batch == batch.floor())
            & (left >= 0)
            & (top >= 0)
            & (right > left)
            & (bottom > top)
            & (right * spatial_scale <= features.size(3))
            & (bottom * spatial_scale <= features.size(2))
        )
        if torch_npu.get_npu_format(features) in (0, 2) and valid.all():
            return _Pool.apply(features, boxes, spatial_scale)
    return NativeOps.roi_align(
        features,
        rois,
        pooled_h,
        pooled_w,
        spatial_scale,
        sampling_ratio,
        pooled_mode,
        aligned=aligned,
    )
