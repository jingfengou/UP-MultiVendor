#pragma once

#include <cuda_runtime.h>

namespace up_metax {

// Pass the work list as a kernel argument, avoiding a per-step H2D transfer.
struct EmaList {
    static constexpr int capacity = 64;
    float* dst[capacity];
    const float* src[capacity];
    int length[capacity], starts[capacity + 1];
    int count;

    static constexpr int tile = 1024;
};

void ema(const EmaList& list, double decay, cudaStream_t stream);

}  // namespace up_metax
