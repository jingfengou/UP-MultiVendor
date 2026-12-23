#include "resnet.h"

namespace up_metax {
namespace {
constexpr int threads = 256;

// Gather a padded 3x3 NHWC neighbourhood in (row, column, channel) order.
// Zero fill the border directly, without a padded copy of the input.
__global__ void patches(const float4* image, float4* columns, int count, int c,
                        int h, int w, int oh, int ow, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int p = i / c, channel = i % c;
    const int row = p / ow;
    const int y = (row % oh) * stride - 1, x = (p % ow) * stride - 1;
    const int batch = (row / oh) * h;
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const bool valid = y + j >= 0 && y + j < h && x + k >= 0 && x + k < w;
            const int src = ((batch + y + j) * w + x + k) * c + channel;
            columns[(9*p + 3*j + k)*c + channel] = valid ? image[src] : zero;
        }
    }
}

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

// One thread fills a 2x2 input tile for four adjacent NHWC channels.
// The odd-parity subproblems include a leading row/column outside the input.
template <bool projection>
__global__ void merge_dx(const float4* even, const float4* right, const float4* bottom,
                         const float4* corner, float4* out, int count, int c, int h, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int p = i / c;
    const int row = p / w;
    const int dst = i + (row * 2 * w + p) * c;
    out[dst] = even[i];
    if (projection) {
        const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
        out[dst + c] = zero;
        out[dst + 2*w*c] = zero;
        out[dst + (2*w+1)*c] = zero;
    } else {
        const int extra = row / h + 1;
        out[dst + c] = right[i + (row + 1) * c];
        out[dst + 2*w*c] = bottom[i + extra * w * c];
        out[dst + (2*w+1)*c] = corner[i + (extra * (w+1) + row + 1) * c];
    }
}
}  // namespace

void patches3x3(const float* image, float* columns, int n, int c, int h, int w,
                int stride, cudaStream_t stream) {
    const int oh = (h - 1) / stride + 1, ow = (w - 1) / stride + 1;
    const int count = n * (c / 4) * oh * ow;
    patches<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(image), reinterpret_cast<float4*>(columns),
        count, c / 4, h, w, oh, ow, stride);
}

void residual_relu(const float* path, const float* shortcut, float* result, int size,
                   cudaStream_t stream) {
    const int count = size / 4;
    add_relu<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(path), reinterpret_cast<const float4*>(shortcut),
        reinterpret_cast<float4*>(result), count);
}

void merge_stride2(const float* even, const float* right, const float* bottom,
                   const float* corner, float* dx, int n, int c, int h, int w,
                   cudaStream_t stream) {
    const int count = n * c * h * w / 4;
    const int blocks = (count + threads - 1) / threads;
    auto out = reinterpret_cast<float4*>(dx);
    auto base = reinterpret_cast<const float4*>(even);
    if (right) {
        merge_dx<false><<<blocks, threads, 0, stream>>>(
            base, reinterpret_cast<const float4*>(right), reinterpret_cast<const float4*>(bottom),
            reinterpret_cast<const float4*>(corner), out, count, c / 4, h, w);
    } else {
        merge_dx<true><<<blocks, threads, 0, stream>>>(
            base, nullptr, nullptr, nullptr, out, count, c / 4, h, w);
    }
}
}  // namespace up_metax
