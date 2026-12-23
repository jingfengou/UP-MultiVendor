#pragma once

#include <cuda_runtime.h>

namespace up_metax {

void expand_padding(const bool* mask, float* logits, int batch, int rows, int keys,
                    cudaStream_t stream);

}  // namespace up_metax
