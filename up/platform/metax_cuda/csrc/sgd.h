#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace up_metax {

struct SgdTensor {
    float *param, *momentum;
    const float* grad;
    const uint16_t* direction;
    int length, rows, cols, spatial, channels;
    bool param_last, grad_last, transposed;
    float muon_lr, sgd_lr;
};

struct SgdList {
    static constexpr int capacity = 32;
    static constexpr int tile = 1024;
    SgdTensor tensors[capacity];
    int starts[capacity + 1];
    int count;
};

void muon_input(const SgdList& list, float fresh, float momentum, cudaStream_t stream);

void sgd(const SgdList& list, float momentum, float decay, cudaStream_t stream);

}  // namespace up_metax
