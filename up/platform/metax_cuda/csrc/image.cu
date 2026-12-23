#include "image.h"

namespace up_metax {
namespace {

__global__ void convert(int n, const uchar4* src, float4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uchar4 p = src[i];
    constexpr float scale = 1.0f / 255.0f;
    out[i] = make_float4(p.x * scale, p.y * scale, p.z * scale, p.w * scale);
}

// Both feature maps are NHWC. Copy 16 bytes at a time without converting
// any elements, including FP16 features inside a mixed-precision model.
__global__ void nearest_cat(int pixels, int width, int first, int second,
                            const uint4* x, const uint4* skip, uint4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int channels = first + second;
    if (i >= pixels * channels) return;
    int p = i / channels;
    int c = i % channels;
    if (c < first) {
        int source = (p / (width * 2)) * (width / 2) + (p % width) / 2;
        out[i] = x[source * first + c];
    } else {
        out[i] = skip[p * second + (c - first)];
    }
}

}  // namespace

void normalize_u8(int size, const unsigned char* src, float* out, cudaStream_t stream) {
    convert<<<(size - 1) / 1024 + 1, 256, 0, stream>>>(
        size / 4, reinterpret_cast<const uchar4*>(src), reinterpret_cast<float4*>(out));
}

void upsample_cat(int pixels, int width, int first, int second, const void* x,
                  const void* skip, void* out, cudaStream_t stream) {
    int blocks = (pixels * (first + second) - 1) / 256 + 1;
    nearest_cat<<<blocks, 256, 0, stream>>>(pixels, width, first, second,
        static_cast<const uint4*>(x), static_cast<const uint4*>(skip), static_cast<uint4*>(out));
}

}  // namespace up_metax
