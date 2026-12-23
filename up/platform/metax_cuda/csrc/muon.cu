#include "muon.h"

namespace up_metax {
namespace {

__device__ inline float expand(uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline uint16_t bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

template <bool add>
__global__ void polynomial(MuonList list, float factor) {
    int lo = 0, hi = list.count;
    while (hi > lo + 1) {
        int pivot = (lo + hi) / 2;
        if (list.starts[pivot] <= blockIdx.x) lo = pivot;
        else hi = pivot;
    }
    const auto& t = list.entries[lo];
    int base = (blockIdx.x - list.starts[lo]) * MuonList::tile;
    #pragma unroll
    for (int lane = 0; lane < MuonList::tile / 256; ++lane) {
        int i = base + threadIdx.x + 256 * lane;
        if (i >= t.length) continue;
        int d = t.columns ? (i % t.columns) * t.rows + i / t.columns : i;
        float value = expand(t.src[i]);
        if (add) {
            // Preserve the eager BF16 product rounding before the addition.
            uint16_t product = bf16(expand(t.dst[d]) * factor);
            t.dst[d] = bf16(expand(product) + value);
        } else {
            t.dst[d] = bf16(value * factor);
        }
    }
}

}  // namespace

void muon_poly(const MuonList& list, float factor, bool add, cudaStream_t stream) {
    int blocks = list.starts[list.count];
    if (add) polynomial<true><<<blocks, 256, 0, stream>>>(list, factor);
    else polynomial<false><<<blocks, 256, 0, stream>>>(list, factor);
}

}  // namespace up_metax
