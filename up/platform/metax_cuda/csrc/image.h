#pragma once

#include <cuda_runtime.h>

namespace up_metax {

struct BoxTransform {
    float pad_x, pad_y, inverse, width, height;
};

// Launch arguments carry the geometry of one batch without a device copy.
struct BoxBatch {
    static constexpr int kCapacity = 64;
    BoxTransform images[kCapacity];
};

void restore_boxes(const float* src, float* out, int batch, int count,
                   const BoxBatch& transforms, cudaStream_t stream);

void normalize_u8(int size, const unsigned char* src, float* out, cudaStream_t stream);

void detr_image(int height, int width, int padded_height, int padded_width,
                const unsigned char* src, const float* lut, float* out, bool* mask,
                cudaStream_t stream);

void upsample_cat(int pixels, int width, int first, int second, const void* x,
                  const void* skip, void* out, cudaStream_t stream);

}  // namespace up_metax
