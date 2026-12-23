#pragma once

#include <cuda_runtime.h>

namespace up_metax {
void residual_relu(const float* path, const float* shortcut, float* result, int size,
                   cudaStream_t stream);
}  // namespace up_metax
