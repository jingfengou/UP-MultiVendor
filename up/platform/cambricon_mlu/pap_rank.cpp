#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <framework/core/MLUStream.h>
#include <cnrt.h>
#include <limits>

extern "C" void pap_rank_launch(const float*, const float*, float*, float*, float*, int, cnrtQueue_t);

std::vector<at::Tensor> pap_rank(const at::Tensor& x, const at::Tensor& coeff) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && coeff.device() == x.device());
    TORCH_CHECK(x.is_contiguous() && coeff.is_contiguous() && coeff.numel() == 30);
    TORCH_CHECK(x.scalar_type() == at::kFloat && coeff.scalar_type() == at::kFloat);
    TORCH_CHECK(x.numel() > 0 && x.numel() <= std::numeric_limits<int>::max() - 1048576);
    c10::DeviceGuard guard(x.device());
    auto h1 = at::empty_like(x), h2 = at::empty_like(x), grad = at::empty_like(x);
    pap_rank_launch(x.data_ptr<float>(), coeff.data_ptr<float>(), h1.data_ptr<float>(), h2.data_ptr<float>(),
                    grad.data_ptr<float>(), x.numel(), torch_mlu::getCurrentMLUStream().stream());
    return {h1, h2, grad};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pap_rank", &pap_rank);
    m.attr("quality_curves") = true;
}
