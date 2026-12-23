#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>

__device__ inline float evaluate(float x, const float* c, float& slope) {
    int j = 0;
#pragma unroll
    for (int k = 1; k < 5; ++k)
        j += (x > c[k] || (c[k] == 0.0f && x == 0.0f));
    slope = c[10 + j];
    return __fadd_rn(c[5 + j], __fmul_rn(slope, x - c[j]));
}

__global__ void pap_curves(const float* x, const float* coeff, float* h1, float* h2, float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float slope;
        h1[i] = evaluate(x[i], coeff, slope);
        h2[i] = evaluate(x[i], coeff + 15, slope);
        g[i] = slope;
    }
}

std::vector<at::Tensor> pap_rank(const at::Tensor& x, const at::Tensor& coeff) {
    TORCH_CHECK(x.is_cuda() && coeff.device() == x.device());
    TORCH_CHECK(x.is_contiguous() && coeff.is_contiguous() && coeff.numel() == 30);
    TORCH_CHECK(x.scalar_type() == at::kFloat && coeff.scalar_type() == at::kFloat);
    TORCH_CHECK(x.numel() > 0 && x.numel() < 2147483000);
    c10::cuda::CUDAGuard guard(x.device());
    auto h1 = at::empty_like(x), h2 = at::empty_like(x), g = at::empty_like(x);
    const int n = x.numel();
    pap_curves<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), coeff.data_ptr<float>(), h1.data_ptr<float>(), h2.data_ptr<float>(),
        g.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h1, h2, g};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pap_rank", &pap_rank); }
