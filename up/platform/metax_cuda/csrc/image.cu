#include "image.h"

namespace up_metax {
namespace {

__device__ float unpad(float coord, float pad, float inverse, float upper) {
    float v = (coord - pad) * inverse;
    return v < 0.f ? 0.f : (v > upper ? upper : v);
}

__global__ void restore(const float* src, float* out, int count, BoxBatch transforms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int image = blockIdx.y;
    int base = 6 * (image * count + i);
    BoxTransform t = transforms.images[image];
    out[base] = unpad(src[base], t.pad_x, t.inverse, t.width);
    out[base + 1] = unpad(src[base + 1], t.pad_y, t.inverse, t.height);
    out[base + 2] = unpad(src[base + 2], t.pad_x, t.inverse, t.width);
    out[base + 3] = unpad(src[base + 3], t.pad_y, t.inverse, t.height);
    out[base + 4] = src[base + 4];
    out[base + 5] = src[base + 5];
}

__global__ void convert(int n, const uchar4* src, float4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uchar4 p = src[i];
    constexpr float scale = 1.0f / 255.0f;
    out[i] = make_float4(p.x * scale, p.y * scale, p.z * scale, p.w * scale);
}

// Convert one packed RGB image to the original padded NCHW layout. Each
// channel's 256 entries were evaluated by the original CPU transform.
__global__ void pad_rgb(int height, int width, int plane, int stride,
                        const unsigned char* src, const float* lut, float* out, bool* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= plane) return;
    int y = i / stride;
    int x = i - y * stride;
    bool pad = y >= height || x >= width;
    int offset = 3 * (y * width + x);
    mask[i] = pad;
    out[i] = pad ? 0.f : lut[src[offset]];
    out[i + plane] = pad ? 0.f : lut[256 + src[offset + 1]];
    out[i + 2 * plane] = pad ? 0.f : lut[512 + src[offset + 2]];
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

void restore_boxes(const float* src, float* out, int batch, int count,
                   const BoxBatch& transforms, cudaStream_t stream) {
    restore<<<dim3((count + 127) / 128, batch), 128, 0, stream>>>(src, out, count, transforms);
}

void normalize_u8(int size, const unsigned char* src, float* out, cudaStream_t stream) {
    convert<<<(size - 1) / 1024 + 1, 256, 0, stream>>>(
        size / 4, reinterpret_cast<const uchar4*>(src), reinterpret_cast<float4*>(out));
}

void detr_image(int height, int width, int padded_height, int padded_width,
                const unsigned char* src, const float* lut, float* out, bool* mask,
                cudaStream_t stream) {
    int plane = padded_height * padded_width;
    pad_rgb<<<(plane + 255) / 256, 256, 0, stream>>>(
        height, width, plane, padded_width, src, lut, out, mask);
}

void upsample_cat(int pixels, int width, int first, int second, const void* x,
                  const void* skip, void* out, cudaStream_t stream) {
    int blocks = (pixels * (first + second) - 1) / 256 + 1;
    nearest_cat<<<blocks, 256, 0, stream>>>(pixels, width, first, second,
        static_cast<const uint4*>(x), static_cast<const uint4*>(skip), static_cast<uint4*>(out));
}

}  // namespace up_metax
