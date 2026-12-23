#include "activation.h"
#include <cstdint>

namespace up_metax {
namespace {
constexpr int threads = 256;

enum class Mode { Affine, Residual, Projection, Silu };

// Load four adjacent elements when each channel is naturally aligned. For
// irregular COCO shapes, process one lane without crossing channel boundaries.
template <int width>
struct alignas(sizeof(float) * width) Pack {
    float v[width];
};

template <Mode mode, bool backward, bool last, int width>
__global__ void activation(Shape s, const float* __restrict__ x,
                           const float* __restrict__ scale, const float* __restrict__ bias,
                           const float* __restrict__ skip, const float* __restrict__ skip_scale,
                           const float* __restrict__ skip_bias, float* out, float* dskip) {
    int offset = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (offset >= (last ? s.size : s.spatial)) return;
    int idx = last ? offset : (blockIdx.z * s.channels + blockIdx.y) * s.spatial + offset;
    int channel = last ? offset % s.channels : blockIdx.y;
    using V = Pack<width>;
    V source = *reinterpret_cast<const V*>(x + idx);
    V other, result, grad_skip;
    if (backward || mode == Mode::Residual || mode == Mode::Projection)
        other = *reinterpret_cast<const V*>(skip + idx);

    #pragma unroll
    for (int i = 0; i < width; ++i) {
        int c = last ? channel + i : channel;
        if (backward) {
            // In backward, x contains dY and skip contains the saved output.
            float grad = other.v[i] <= 0.0f ? 0.0f : source.v[i];
            result.v[i] = grad * scale[c];
            if (mode == Mode::Residual) grad_skip.v[i] = grad;
            if (mode == Mode::Projection) grad_skip.v[i] = grad * skip_scale[c];
        } else if (mode == Mode::Silu) {
            float z = source.v[i] + bias[c];
            // MACA's native SiLU uses the fast reciprocal. Plain FP32 division
            // rounds differently even when the exponential is identical.
            result.v[i] = z * __fdividef(1.0f, 1.0f + __expf(-z));
        } else {
            // --fmad=false retains the two FP32 rounding points.
            float z = source.v[i] * scale[c] + bias[c];
            if (mode == Mode::Residual) z += other.v[i];
            if (mode == Mode::Projection) z += other.v[i] * skip_scale[c] + skip_bias[c];
            result.v[i] = z < 0.0f ? 0.0f : z;
        }
    }
    *reinterpret_cast<V*>(out + idx) = result;
    if (backward && mode != Mode::Affine)
        *reinterpret_cast<V*>(dskip + idx) = grad_skip;
}

template <Mode mode, bool backward>
void launch(Shape s, const float* x, const float* scale, const float* bias,
            const float* skip, const float* ss, const float* sb, float* out, float* dskip,
            cudaStream_t stream) {
    bool aligned = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(skip)) % 16 == 0;
    bool packed = aligned && ((s.channels_last ? s.channels : s.spatial) % 4 == 0);
    unsigned int tile = threads * (packed ? 4 : 1);
    dim3 grid(s.channels_last ? (s.size - 1) / tile + 1 : (s.spatial - 1) / tile + 1,
              s.channels_last ? 1 : s.channels, s.channels_last ? 1 : s.size / (s.channels * s.spatial));
    if (s.channels_last) {
        if (packed)
            activation<mode, backward, true, 4><<<grid, threads, 0, stream>>>(s, x, scale, bias, skip, ss, sb, out, dskip);
        else
            activation<mode, backward, true, 1><<<grid, threads, 0, stream>>>(s, x, scale, bias, skip, ss, sb, out, dskip);
    } else {
        if (packed)
            activation<mode, backward, false, 4><<<grid, threads, 0, stream>>>(s, x, scale, bias, skip, ss, sb, out, dskip);
        else
            activation<mode, backward, false, 1><<<grid, threads, 0, stream>>>(s, x, scale, bias, skip, ss, sb, out, dskip);
    }
}
}  // namespace

void affine_relu(Shape s, const float* x, const float* scale, const float* bias,
                 const float* skip, const float* ss, const float* sb, float* out,
                 cudaStream_t stream) {
    if (ss)
        launch<Mode::Projection, false>(s, x, scale, bias, skip, ss, sb, out, nullptr, stream);
    else if (skip)
        launch<Mode::Residual, false>(s, x, scale, bias, skip, ss, sb, out, nullptr, stream);
    else
        launch<Mode::Affine, false>(s, x, scale, bias, skip, ss, sb, out, nullptr, stream);
}

void bias_silu(Shape s, const float* x, const float* bias, float* out, cudaStream_t stream) {
    launch<Mode::Silu, false>(s, x, nullptr, bias, nullptr, nullptr, nullptr, out, nullptr, stream);
}

}  // namespace up_metax
