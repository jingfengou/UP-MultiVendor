#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <framework/core/MLUStream.h>
#include <cnrt.h>
#include <limits>
#include <optional>

extern "C" void residual_f32(float*, const float*, const float*, const float*, int, cnrtQueue_t);

namespace {
at::Tensor residual_relu(const at::Tensor& x, const at::Tensor& skip,
                         const std::optional<at::Tensor>& activation) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.device() == skip.device());
    TORCH_CHECK(x.scalar_type() == at::kFloat && skip.scalar_type() == at::kFloat);
    TORCH_CHECK(x.dim() == 4 && x.sizes() == skip.sizes() &&
                x.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                skip.is_contiguous(at::MemoryFormat::ChannelsLast));
    TORCH_CHECK(x.numel() > 0 && x.numel() < std::numeric_limits<int>::max() - 16384);
    if (activation) {
        TORCH_CHECK(activation->device() == x.device() && activation->scalar_type() == at::kFloat &&
                    activation->sizes() == x.sizes() &&
                    activation->is_contiguous(at::MemoryFormat::ChannelsLast));
    }
    c10::DeviceGuard guard(x.device());
    auto out = at::empty_like(x);
    residual_f32(out.data_ptr<float>(), x.data_ptr<float>(), skip.data_ptr<float>(),
                 activation ? activation->data_ptr<float>() : nullptr, x.numel(),
                 torch_mlu::getCurrentMLUStream().stream());
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("residual_relu", &residual_relu, pybind11::arg("x"), pybind11::arg("skip"),
          pybind11::arg("activation") = pybind11::none());
}
