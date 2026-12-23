#pragma once

#include <cuda_runtime.h>

namespace up_metax {

void normalize_u8(int size, const unsigned char* src, float* out, cudaStream_t stream);

void upsample_cat(int pixels, int width, int first, int second, const void* x,
                  const void* skip, void* out, cudaStream_t stream);

}  // namespace up_metax
