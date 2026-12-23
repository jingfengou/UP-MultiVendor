#include "ema.h"

namespace up_metax {
namespace {

__global__ void update(EmaList list, float decay, float weight) {
    int lo = 0, hi = list.count;
    while (hi > lo + 1) {
        int mid = (lo + hi) / 2;
        if (list.starts[mid] <= blockIdx.x)
            lo = mid;
        else
            hi = mid;
    }

    int base = (blockIdx.x - list.starts[lo]) * EmaList::tile;
    float* dst = list.dst[lo];
    const float* src = list.src[lo];
    #pragma unroll
    for (int lane = 0; lane < EmaList::tile / 256; ++lane) {
        int i = base + threadIdx.x + lane * 256;
        // Preserve separate scalar casts and rounding of both products.
        if (i < list.length[lo]) dst[i] = dst[i] * decay + src[i] * weight;
    }
}

}  // namespace

void ema(const EmaList& list, double decay, cudaStream_t stream) {
    update<<<list.starts[list.count], 256, 0, stream>>>(list, float(decay), float(1.0 - decay));
}

}  // namespace up_metax
