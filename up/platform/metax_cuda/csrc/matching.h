#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace up_metax {
struct Matching {
    static constexpr int capacity = 64;
    int layers, batch, queries, classes, targets;
    int end[capacity];
    float bbox, category, giou;
};

void matching_cost(Matching dims, const float* prob, const float* boxes,
                   const int64_t* labels, const float* targets, const float* l1, float* costs,
                   cudaStream_t stream);
}  // namespace up_metax
