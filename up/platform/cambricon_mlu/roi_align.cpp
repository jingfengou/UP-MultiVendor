#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <framework/core/MLUStream.h>
#include <cnrt.h>

extern "C" void roi_align_forward_launch(const float*, const float*, float*, int, int, int, int, float,
                                          cnrtQueue_t);

namespace {
at::Tensor forward(const at::Tensor& features, const at::Tensor& boxes, float scale) {
    TORCH_CHECK(features.device().type() == c10::DeviceType::PrivateUse1 && boxes.device() == features.device());
    TORCH_CHECK(features.scalar_type() == at::kFloat && boxes.scalar_type() == at::kFloat);
    TORCH_CHECK(features.dim() == 4 && features.size(1) == 256);
    TORCH_CHECK(boxes.is_contiguous() && boxes.dim() == 2 && boxes.size(1) == 5);
    const int batch = features.size(0), height = features.size(2), width = features.size(3);
    TORCH_CHECK(batch > 0 && batch <= 64 && height > 0 && height <= 256 && width > 0 && width <= 256);
    TORCH_CHECK(boxes.size(0) <= 65536);
    c10::DeviceGuard guard(features.device());
    auto x = features.permute({0, 2, 3, 1}).contiguous();
    auto out = at::empty({boxes.size(0), 7, 7, 256}, features.options());
    if (boxes.size(0) > 0) {
        roi_align_forward_launch(x.data_ptr<float>(), boxes.data_ptr<float>(), out.data_ptr<float>(),
                                 boxes.size(0), batch, height, width, scale,
                                 torch_mlu::getCurrentMLUStream().stream());
    }
    return out.permute({0, 3, 1, 2});
}
}  // namespace

extern "C" void roi_align_backward_launch(const float*, const float*, float*, int, int, int, int, float,
                                          cnrtQueue_t);

namespace {
at::Tensor backward(const at::Tensor& grad, const at::Tensor& boxes, int batch, int height, int width,
                    float scale) {
    TORCH_CHECK(grad.device().type() == c10::DeviceType::PrivateUse1 && boxes.device() == grad.device());
    TORCH_CHECK(grad.scalar_type() == at::kFloat && boxes.scalar_type() == at::kFloat);
    TORCH_CHECK(grad.dim() == 4 && grad.size(1) == 256 && grad.size(2) == 7 && grad.size(3) == 7);
    TORCH_CHECK(boxes.is_contiguous() && boxes.dim() == 2 && boxes.size(1) == 5 &&
                boxes.size(0) == grad.size(0));
    TORCH_CHECK(batch > 0 && batch <= 64 && height > 0 && height <= 256 && width > 0 && width <= 256);
    TORCH_CHECK(grad.size(0) <= 65536);

    c10::DeviceGuard guard(grad.device());
    // Width first so a bin column (7 x 256) can be read in one vector operation.
    auto columns = grad.permute({0, 3, 2, 1}).contiguous();
    auto dx = at::zeros({batch, height, width, 256}, grad.options());
    if (grad.size(0) > 0) {
        roi_align_backward_launch(columns.data_ptr<float>(), boxes.data_ptr<float>(), dx.data_ptr<float>(),
                                  grad.size(0), batch, height, width, scale,
                                  torch_mlu::getCurrentMLUStream().stream());
    }
    return dx.permute({0, 3, 1, 2});
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
}
