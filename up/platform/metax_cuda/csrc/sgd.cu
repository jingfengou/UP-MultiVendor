#include "sgd.h"

namespace up_metax {
namespace {

__device__ __forceinline__ int tensor_index(const SgdList& list) {
    int lo = 0, hi = list.count;
    while (hi > lo + 1) {
        int mid = (lo + hi) / 2;
        if (list.starts[mid] <= blockIdx.x)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Match the two branches of native FP32 lerp. "fresh" is rounded from
// Python's 1 - momentum, independently of the rounded momentum.
__device__ __forceinline__ float mix(float begin, float end, float weight) {
    float delta = end - begin;
    return fabsf(weight) < 0.5f ? fmaf(weight, delta, begin)
                                : fmaf(weight - 1.0f, delta, end);
}

__global__ void prepare_input(SgdList list, float fresh, float momentum) {
    int lo = tensor_index(list);
    const SgdTensor& t = list.tensors[lo];
    int base = (blockIdx.x - list.starts[lo]) * SgdList::tile;
    #pragma unroll
    for (int lane = 0; lane < SgdList::tile / 256; ++lane) {
        int i = base + threadIdx.x + lane * 256;
        if (i >= t.length) continue;
        // A contiguous matrix is indexed in logical OIHW order. MACA may
        // store convolution gradients and their momentum as OHWI.
        int gi = i, bi = i;
        if (t.grad_last || t.param_last) {
            int c = i % t.cols;
            int physical = i - c + (c % t.spatial) * t.channels + c / t.spatial;
            if (t.grad_last) gi = physical;
            if (t.param_last) bi = physical;
        }
        float g = t.grad[gi];
        float b = mix(t.momentum[bi], g, fresh);
        t.momentum[bi] = b;
        t.param[i] = mix(g, b, momentum);
    }
}

__global__ void nesterov(SgdList list, float momentum, float decay) {
    int lo = tensor_index(list);
    const SgdTensor& t = list.tensors[lo];
    int base = (blockIdx.x - list.starts[lo]) * SgdList::tile;
    #pragma unroll
    for (int lane = 0; lane < SgdList::tile / 256; ++lane) {
        int i = base + threadIdx.x + lane * 256;
        if (i >= t.length) continue;
        int p = i, g = i, m = i;
        if (t.param_last || t.grad_last || t.transposed) {
            int r = i / t.cols;
            int c = i % t.cols;
            int nhwc = r * t.cols + (c % t.spatial) * t.channels + c / t.spatial;
            if (t.param_last) p = nhwc;
            if (t.grad_last) g = nhwc;
            if (t.transposed) m = c * t.rows + r;
        }
        float param = t.param[p];
        float grad = t.grad[g];
        if (t.direction) {
            // Newton-Schulz still runs in BF16. Widen its already rounded
            // result exactly before applying the FP32 parameter update.
            float direction = __uint_as_float(static_cast<unsigned>(t.direction[m]) << 16);
            param = fmaf(-t.muon_lr, direction, param);
        }
        // Weight decay uses the parameter after the optional Muon step.
        if (decay != 0.f) grad = fmaf(decay, param, grad);
        float buffer = t.momentum[p] * momentum + grad;
        t.momentum[p] = buffer;
        float delta = fmaf(momentum, buffer, grad);
        t.param[p] = fmaf(-t.sgd_lr, delta, param);
    }
}

}  // namespace

void muon_input(const SgdList& list, float fresh, float momentum, cudaStream_t stream) {
    prepare_input<<<list.starts[list.count], 256, 0, stream>>>(list, fresh, momentum);
}

void sgd(const SgdList& list, float momentum, float decay, cudaStream_t stream) {
    nesterov<<<list.starts[list.count], 256, 0, stream>>>(list, momentum, decay);
}

}  // namespace up_metax
