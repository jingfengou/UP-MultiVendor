#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {
using at::Tensor;

// Winograd F(4x4, 3x3). One thread transforms a tile of a single channel.
// Each map is applied to the rows and then columns of the tile.
enum Map { Input, Filter, Output, GradOutput, GradFilter };

template <Map op>
__device__ __forceinline__ void map_line(const float* a, float* b) {
    if constexpr (op == Input) {  // B^T
        const float u = a[4] - 4.f * a[2], v = a[3] - 4.f * a[1];
        const float p = a[4] - a[2], q = 2.f * (a[3] - a[1]);
        b[0] = 4.f * a[0] - 5.f * a[2] + a[4];
        b[1] = u + v;
        b[2] = u - v;
        b[3] = p + q;
        b[4] = p - q;
        b[5] = 4.f * a[1] - 5.f * a[3] + a[5];
    } else if constexpr (op == Filter) {  // G
        const float u = a[0] + a[2], v = a[0] + 4.f * a[2];
        b[0] = .25f * a[0];
        b[1] = -(u + a[1]) * (1.f / 6);
        b[2] = -(u - a[1]) * (1.f / 6);
        b[3] = (v + 2.f * a[1]) * (1.f / 24);
        b[4] = (v - 2.f * a[1]) * (1.f / 24);
        b[5] = a[2];
    } else if constexpr (op == Output) {  // A^T
        const float u = a[1] + a[2], v = a[1] - a[2];
        const float p = a[3] + a[4], q = a[3] - a[4];
        b[0] = a[0] + u + p;
        b[1] = v + 2.f * q;
        b[2] = u + 4.f * p;
        b[3] = v + 8.f * q + a[5];
    } else if constexpr (op == GradOutput) {  // A
        const float u = a[0] + a[2], v = a[1] + a[3];
        const float p = a[0] + 4.f * a[2], q = 2.f * a[1] + 8.f * a[3];
        b[0] = a[0];
        b[1] = u + v;
        b[2] = u - v;
        b[3] = p + q;
        b[4] = p - q;
        b[5] = a[3];
    } else {  // G^T
        const float u = a[1] + a[2], v = a[1] - a[2];
        const float p = a[3] + a[4], q = a[3] - a[4];
        b[0] = .25f * a[0] - u * (1.f / 6) + p * (1.f / 24);
        b[1] = -v * (1.f / 6) + q * (1.f / 12);
        b[2] = a[5] + (p - u) * (1.f / 6);
    }
}

template <Map op>
__global__ void map_tiles(const float* src, float* dst, int count, int channels, int h, int w) {
    constexpr int in = op == Filter ? 3 : op == GradOutput ? 4 : 6;
    constexpr int out = op == GradFilter ? 3 : op == Output ? 4 : 6;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const int c = id % channels, tile = id / channels;
    const int row = tile / (w / 4), left = (tile % (w / 4)) * 4;
    const int n = row / (h / 4), top = (row % (h / 4)) * 4;
    float tmp[out][in];
#pragma unroll
    for (int i = 0; i < in; ++i) {
        float line[in], result[out];
#pragma unroll
        for (int j = 0; j < in; ++j) {
            if constexpr (op == Input || op == GradOutput) {
                constexpr int pad = op == Input ? 1 : 0;
                const int y = top + i - pad, x = left + j - pad;
                const bool valid = op == GradOutput || (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w));
                line[j] = valid ? src[((n * h + y) * w + x) * channels + c] : 0.f;
            } else if constexpr (op == Filter) {
                line[j] = src[(tile * 9 + i * 3 + j) * channels + c];
            } else {
                line[j] = src[(i * in + j) * count + id];
            }
        }
        map_line<op>(line, result);
#pragma unroll
        for (int j = 0; j < out; ++j) tmp[j][i] = result[j];
    }
#pragma unroll
    for (int i = 0; i < out; ++i) {
        float result[out];
        map_line<op>(tmp[i], result);
#pragma unroll
        for (int j = 0; j < out; ++j) {
            if constexpr (op == Output)
                dst[((n * h + top + j) * w + left + i) * channels + c] = result[j];
            else if constexpr (op == GradFilter)
                dst[(tile * 9 + j * 3 + i) * channels + c] = result[j];
            else
                dst[(j * out + i) * count + id] = result[j];
        }
    }
}

template <Map op>
Tensor transform(const Tensor& src, int h, int w) {
    const int channels = src.size(-1);
    const int tiles = (h / 4) * (w / 4);
    Tensor dst;
    int count;
    if constexpr (op == Input || op == GradOutput || op == Filter) {
        const int rows = src.size(0) * (op == Filter ? 1 : tiles);
        count = rows * channels;
        dst = at::empty({36, rows, channels}, src.options());
    } else {
        count = src.size(1) * channels;
        if constexpr (op == GradFilter)
            dst = at::empty({src.size(1), 3, 3, channels}, src.options());
        else
            dst = at::empty({src.size(1) / tiles, h, w, channels}, src.options());
    }
    map_tiles<op><<<(count + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<float>(), dst.data_ptr<float>(), count, channels, h, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

Tensor nhwc(const Tensor& t) {
    return t.permute({0, 2, 3, 1}).contiguous();
}
}  // namespace

std::tuple<at::Tensor, at::Tensor> pyramid_backward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy) {
    TORCH_CHECK(x.is_cuda() && x.device() == dy.device() && x.device() == weight.device());
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                dy.scalar_type() == at::kFloat);
    TORCH_CHECK(x.dim() == 4 && x.sizes() == dy.sizes() && x.size(1) == 256);
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({256, 256, 3, 3}));
    TORCH_CHECK(x.size(0) == 16 && x.size(2) == x.size(3) && (x.size(2) == 64 || x.size(2) == 128));
    c10::cuda::CUDAGuard guard(x.device());
    const int n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    const auto grad = nhwc(dy);
    at::Tensor dx;
    {
        // dX is a padded convolution with the transposed, rotated filter.
        auto data = transform<Input>(grad, h, w);
        auto kernel = transform<Filter>(nhwc(weight.transpose(0, 1).flip({2, 3})), h, w);
        dx = transform<Output>(at::bmm(data, kernel.transpose(1, 2)), h, w);
    }
    // Reduce over spatial tiles first, then sum the per-image contributions to dW.
    auto data = transform<Input>(nhwc(x), h, w).view({36 * n, -1, c});
    auto delta = transform<GradOutput>(grad, h, w).view({36 * n, -1, c});
    auto product = at::bmm(delta.transpose(1, 2), data).view({36, n, c, c}).sum(1);
    auto dw = transform<GradFilter>(product, h, w);
    return {dx.permute({0, 3, 1, 2}), dw.permute({0, 3, 1, 2}).contiguous(weight.suggest_memory_format())};
}
