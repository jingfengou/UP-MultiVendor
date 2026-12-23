#pragma once

#include <cuda_runtime.h>

namespace up_metax {
void patches3x3(const float* image, float* columns, int n, int c, int h, int w,
                int stride, cudaStream_t stream);

void residual_relu(const float* path, const float* shortcut, float* result, int size,
                   cudaStream_t stream);

void merge_stride2(const float* even, const float* right, const float* bottom,
                   const float* corner, float* dx, int n, int c, int h, int w,
                   cudaStream_t stream);
}  // namespace up_metax
