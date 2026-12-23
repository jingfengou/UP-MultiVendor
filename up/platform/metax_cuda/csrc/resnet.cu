#include "resnet.h"

namespace up_metax {
namespace {
constexpr int threads = 256;

__device__ float relu(float x) {
    return x < 0.f ? 0.f : x;
}

__global__ void add_relu(const float4* a, const float4* b, float4* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float4 x = a[i], y = b[i];
    out[i] = make_float4(relu(x.x + y.x), relu(x.y + y.y),
                         relu(x.z + y.z), relu(x.w + y.w));
}
}  // namespace

void residual_relu(const float* path, const float* shortcut, float* result, int size,
                   cudaStream_t stream) {
    const int count = size / 4;
    add_relu<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(path), reinterpret_cast<const float4*>(shortcut),
        reinterpret_cast<float4*>(result), count);
}
}  // namespace up_metax
