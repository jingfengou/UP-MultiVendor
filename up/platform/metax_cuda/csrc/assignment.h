#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace up_metax {

struct Assignment {
    int batch, targets, anchors, topk;
};

void inside(Assignment dims, const float* anchors, const float* boxes, const bool* valid,
            float eps, bool* mask, cudaStream_t stream);

void metrics(Assignment dims, const bool* mask, const float* targets, const float* boxes,
             const int64_t* labels, const void* scores, int classes, bool fp16,
             float* overlaps, float* alignment, cudaStream_t stream);

void choose(Assignment dims, const bool* mask, const float* overlaps, const float* alignment,
            const int64_t* best, int* winners, float* selected, cudaStream_t stream);

void normalize(Assignment dims, const float* overlaps, const float* alignment, const int64_t* last,
               float* max_stats, float eps, int* winners, int64_t* index, bool* foreground,
               float* weight, cudaStream_t stream);

}  // namespace up_metax
