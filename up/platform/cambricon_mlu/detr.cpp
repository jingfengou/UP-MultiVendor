#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <framework/core/MLUStream.h>
#include <cnrt.h>
#include <limits>
#include <optional>

extern "C" void detr_affine(bool, const float*, const float*, const float*, const float*, float*,
                            float*, int, int, int, cnrtQueue_t);
extern "C" void detr_pad(const unsigned char*, float*, int, int, int, cnrtQueue_t);

namespace {
using at::Tensor;

std::vector<Tensor> affine(const Tensor& x, const Tensor& scale, const std::optional<Tensor>& bias,
                           const std::optional<Tensor>& other, bool residual_grad) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.scalar_type() == at::kFloat && x.dim() == 4 && x.numel() > 0 &&
                x.numel() < std::numeric_limits<int>::max() - 8192);
    const auto fmt = x.is_contiguous(at::MemoryFormat::ChannelsLast)
                         ? at::MemoryFormat::ChannelsLast
                         : at::MemoryFormat::Contiguous;
    const int c = x.size(1);
    TORCH_CHECK(x.is_contiguous(fmt) && c >= 64 && c <= 2048 && 8192 % c == 0);
    auto coefficient = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat && t.dim() == 1 &&
                    t.numel() == c && t.is_contiguous());
        return t.data_ptr<float>();
    };
    if (other) {
        TORCH_CHECK(other->device() == x.device() && other->scalar_type() == at::kFloat &&
                    other->sizes() == x.sizes() && other->is_contiguous(fmt));
    }
    TORCH_CHECK(bias || other);
    TORCH_CHECK(!residual_grad || !bias);
    c10::DeviceGuard guard(x.device());
    auto out = at::empty_like(x), skip = residual_grad ? at::empty_like(x) : Tensor();
    int plane = fmt == at::MemoryFormat::ChannelsLast ? 0 : x.size(2) * x.size(3);
    detr_affine(!bias, x.data_ptr<float>(), other ? other->data_ptr<float>() : nullptr,
                coefficient(scale), bias ? coefficient(*bias) : nullptr, out.data_ptr<float>(),
                residual_grad ? skip.data_ptr<float>() : nullptr, x.numel(), c, plane,
                torch_mlu::getCurrentMLUStream().stream());
    return {out, skip};
}

Tensor pad_rows(const Tensor& mask, int heads) {
    TORCH_CHECK(mask.device().type() == c10::DeviceType::PrivateUse1 &&
                mask.scalar_type() == at::kBool && mask.dim() == 2 && mask.is_contiguous() &&
                mask.numel() > 0 && heads > 0 && heads <= 32 &&
                mask.numel() < (std::numeric_limits<int>::max() - 2048) / heads);
    c10::DeviceGuard guard(mask.device());
    auto bias =
        at::empty({mask.size(0) * heads, 1, mask.size(1)}, mask.options().dtype(at::kFloat));
    detr_pad(static_cast<const unsigned char*>(mask.data_ptr()), bias.data_ptr<float>(),
             bias.size(0), heads, mask.size(1), torch_mlu::getCurrentMLUStream().stream());
    return bias;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("affine", &affine);
    m.def("pad_rows", &pad_rows);
}
