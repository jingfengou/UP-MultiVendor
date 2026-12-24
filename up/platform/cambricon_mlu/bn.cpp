#include <ATen/ATen.h>
#include <aten/cnnl/cnnlHandle.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cnnl.h>
#include <optional>

namespace {
void check(cnnlStatus_t status) {
    TORCH_CHECK(status == CNNL_STATUS_SUCCESS, "Fused BN: ", cnnlGetErrorString(status));
}

struct Descriptors {
    cnnlTensorDescriptor_t image = nullptr;
    cnnlTensorDescriptor_t channel = nullptr;
    cnnlActivationDescriptor_t activation = nullptr;
    cnnlBatchNormOps_t kind;
    Descriptors(const at::Tensor& x, bool residual) {
        int dims[4] = {int(x.size(0)), int(x.size(2)), int(x.size(3)), int(x.size(1))};
        check(cnnlCreateTensorDescriptor(&image));
        check(cnnlCreateTensorDescriptor(&channel));
        check(cnnlSetTensorDescriptor(image, CNNL_LAYOUT_NHWC, CNNL_DTYPE_FLOAT, 4, dims));
        check(cnnlSetTensorDescriptor(channel, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 1, dims + 3));
        check(cnnlCreateActivationDescriptor(&activation));
        int mode = CNNL_ACTIVATION_RELU;
        check(cnnlSetActivationDescAttr(activation, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)));
        kind = residual ? CNNL_BATCHNORM_OPS_BN_ADD_ACTIVATION : CNNL_BATCHNORM_OPS_BN_ACTIVATION;
    }
    ~Descriptors() {
        cnnlDestroyTensorDescriptor(channel);
        cnnlDestroyTensorDescriptor(image);
        cnnlDestroyActivationDescriptor(activation);
    }
};

void validate(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
              const at::Tensor& mean, const at::Tensor& var) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.scalar_type() == at::kFloat);
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast));
    for (const auto* a : {&w, &b, &mean, &var})
        TORCH_CHECK(a->device() == x.device() && a->scalar_type() == at::kFloat && a->is_contiguous() &&
                    a->dim() == 1 && a->numel() == x.size(1));
}

void check_image(const at::Tensor& x, const at::Tensor& z) {
    TORCH_CHECK(z.device() == x.device() && z.sizes() == x.sizes() &&
                z.scalar_type() == at::kFloat && z.is_contiguous(at::MemoryFormat::ChannelsLast));
}

at::Tensor forward(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b, const at::Tensor& mean,
                   const at::Tensor& var, double eps, const std::optional<at::Tensor>& extra) {
    validate(x, w, b, mean, var);
    if (extra) check_image(x, *extra);
    c10::DeviceGuard guard(x.device());
    Descriptors d(x, bool(extra));
    auto out = at::empty_like(x);
    check(cnnlBatchNormForwardInferenceV2(torch_mlu::getCurrentHandle(), d.activation, CNNL_BATCHNORM_SPATIAL,
          d.kind, nullptr, nullptr, d.image, x.data_ptr(), d.channel, w.data_ptr(), b.data_ptr(),
          extra ? d.image : nullptr, extra ? extra->data_ptr() : nullptr, mean.data_ptr(), var.data_ptr(),
          eps, d.image, out.data_ptr()));
    return out;
}

std::vector<at::Tensor> backward(const at::Tensor& x, const at::Tensor& y, const at::Tensor& dy,
                                 const at::Tensor& w, const at::Tensor& b, const at::Tensor& mean,
                                 const at::Tensor& var, double eps, bool residual) {
    validate(x, w, b, mean, var);
    check_image(x, y);
    check_image(x, dy);
    c10::DeviceGuard guard(x.device());
    Descriptors d(x, residual);
    auto h = torch_mlu::getCurrentHandle();
    size_t size = 0;
    check(cnnlGetFrozenBatchNormBackwardWorkspaceSize(h, d.image, &size));
    auto buf = at::empty({int64_t(size)}, x.options().dtype(at::kByte));
    auto dx = at::empty_like(x), dw = at::empty_like(w), db = at::empty_like(b);
    auto dz = residual ? at::empty_like(x) : at::Tensor();
    check(cnnlFrozenBatchNormBackward_v2(h, d.activation, CNNL_BATCHNORM_SPATIAL, d.kind,
        d.image, x.data_ptr(), d.image, y.data_ptr(), d.image, dy.data_ptr(), d.channel, w.data_ptr(), nullptr,
        mean.data_ptr(), var.data_ptr(), eps, buf.data_ptr(), size, residual ? d.image : nullptr,
        residual ? dz.data_ptr() : nullptr, d.image, dx.data_ptr(), dw.data_ptr(), db.data_ptr()));
    return {dx, dw, db, dz};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
}

