#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

// The frozen FPN input needs only dW. Keep each reduction smaller than the
// large spatial reduction selected by MACA for a full C2 batch.
at::Tensor lateral_weight_grad(const at::Tensor& x, const at::Tensor& dy) {
    TORCH_CHECK(x.is_cuda() && x.device() == dy.device());
    TORCH_CHECK(x.scalar_type() == at::kFloat && dy.scalar_type() == at::kFloat);
    TORCH_CHECK(x.dim() == 4 && x.size(0) >= 2 && x.sizes() == dy.sizes());
    const auto channels = x.size(1);
    // Like torch.nn.grad.conv2d_weight, only the filter shape is needed.
    const auto filter = dy.new_empty({1}).expand({channels, channels, 1, 1});
    const auto partial = [&](int64_t start, int64_t count) {
        return std::get<1>(at::convolution_backward(
            dy.narrow(0, start, count), x.narrow(0, start, count), filter,
            std::nullopt, {1, 1}, {0, 0}, {1, 1}, false, {0, 0}, 1, {false, true, false}));
    };
    const auto half = x.size(0) / 2;
    return partial(0, half) + partial(half, x.size(0) - half);
}

std::tuple<at::Tensor, at::Tensor> pyramid_backward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lateral_weight_grad", &lateral_weight_grad);
    m.def("pyramid_backward", &pyramid_backward);
}
