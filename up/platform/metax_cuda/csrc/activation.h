#pragma once

#include <cuda_runtime.h>

namespace up_metax {

struct Shape {
    int size, channels, spatial;
    bool channels_last;
};

void affine_relu(Shape shape, const float* x, const float* scale, const float* bias,
                 const float* skip, const float* skip_scale, const float* skip_bias,
                 float* out, cudaStream_t stream);

void bias_silu(Shape shape, const float* x, const float* bias, float* out, cudaStream_t stream);

}  // namespace up_metax
