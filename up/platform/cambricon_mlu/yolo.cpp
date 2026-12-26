#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <framework/core/MLUStream.h>
#include <cnrt.h>
#include <limits>

extern "C" void yolo_candidates(const float*, const float*, const float*, float*, int, float,
                                cnrtQueue_t);
extern "C" void yolo_bn_silu(const void*, const float*, const float*, const float*, const float*,
                             void*, void*, int, int, cnrtQueue_t);

namespace {
using at::Tensor;
constexpr int anchors = 8400;

void check_float(const Tensor& x, const Tensor& reference) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.device() == reference.device() && x.scalar_type() == at::kFloat &&
                x.is_contiguous());
}

Tensor candidates(const Tensor& xy, const Tensor& boxes, const Tensor& flags, double eps) {
    check_float(xy, boxes);
    check_float(boxes, boxes);
    check_float(flags, boxes);
    TORCH_CHECK(xy.dim() == 2 && xy.size(0) == 2 && xy.size(1) == anchors);
    TORCH_CHECK(boxes.dim() == 3 && boxes.size(2) == 4 && boxes.numel() == flags.numel() * 4);
    TORCH_CHECK(flags.numel() > 0 && flags.numel() <= std::numeric_limits<int>::max() / anchors);
    c10::DeviceGuard guard(boxes.device());
    auto mask = at::empty({boxes.size(0), boxes.size(1), anchors}, boxes.options());
    yolo_candidates(xy.data_ptr<float>(), boxes.data_ptr<float>(), flags.data_ptr<float>(),
                    mask.data_ptr<float>(), flags.numel(), eps,
                    torch_mlu::getCurrentMLUStream().stream());
    return mask;
}

std::vector<Tensor> bn_silu(const Tensor& x, const Tensor& mean, const Tensor& inv,
                            const Tensor& weight, const Tensor& bias) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.scalar_type() == at::kHalf &&
                x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast));
    const int64_t c = x.size(1);
    TORCH_CHECK((c == 32 || c == 64 || c == 128) && x.numel() > 0 && x.numel() % 16384 == 0 &&
                x.numel() <= std::numeric_limits<int>::max() - 524288);
    for (auto v : {&mean, &inv, &weight, &bias}) {
        check_float(*v, x);
        TORCH_CHECK(v->dim() == 1 && v->numel() == c);
    }
    c10::DeviceGuard guard(x.device());
    auto z = at::empty_like(x), y = at::empty_like(x);
    yolo_bn_silu(x.data_ptr(), mean.data_ptr<float>(), inv.data_ptr<float>(),
                 weight.data_ptr<float>(), bias.data_ptr<float>(), z.data_ptr(), y.data_ptr(),
                 x.numel(), c, torch_mlu::getCurrentMLUStream().stream());
    return {z, y};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("candidates", &candidates);
    m.def("bn_silu", &bn_silu);
}
