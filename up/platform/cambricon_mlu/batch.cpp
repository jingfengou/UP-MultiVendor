#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <aten/cnnl/cnnlHandle.h>
#include <memory>
#include <type_traits>
#include <vector>

namespace {
void check(cnnlStatus_t status) {
    TORCH_CHECK(status == CNNL_STATUS_SUCCESS, "CNNL grouped NMS: ", cnnlGetErrorString(status));
}

auto descriptor(const at::Tensor& x, cnnlDataType_t dtype) {
    cnnlTensorDescriptor_t raw;
    check(cnnlCreateTensorDescriptor(&raw));
    std::unique_ptr<std::remove_pointer_t<cnnlTensorDescriptor_t>, decltype(&cnnlDestroyTensorDescriptor)>
        desc(raw, cnnlDestroyTensorDescriptor);
    std::vector<int> dims(x.sizes().begin(), x.sizes().end());
    check(cnnlSetTensorDescriptor(raw, CNNL_LAYOUT_ARRAY, dtype, dims.size(), dims.data()));
    return desc;
}

at::Tensor grouped_nms(const at::Tensor& boxes, const at::Tensor& scores, float threshold, int limit) {
    TORCH_CHECK(boxes.device().type() == c10::DeviceType::PrivateUse1 && boxes.device() == scores.device());
    TORCH_CHECK(boxes.is_contiguous() && scores.is_contiguous());
    TORCH_CHECK(boxes.scalar_type() == at::kFloat && scores.scalar_type() == at::kFloat);
    TORCH_CHECK(boxes.dim() == 3 && scores.dim() == 3 && boxes.size(2) == 4 &&
                boxes.size(0) == scores.size(0) && boxes.size(1) == scores.size(2));
    TORCH_CHECK(0 <= threshold && threshold <= 1);
    TORCH_CHECK(limit > 0 && limit <= boxes.size(1) && boxes.size(0) > 0 && scores.size(1) > 0);
    const c10::DeviceGuard device(boxes.device());
    auto handle = torch_mlu::getCurrentHandle();
    cnnlNmsDescriptor_t raw;
    check(cnnlCreateNmsDescriptor(&raw));
    std::unique_ptr<std::remove_pointer_t<cnnlNmsDescriptor_t>, decltype(&cnnlDestroyNmsDescriptor)>
        desc(raw, cnnlDestroyNmsDescriptor);
    auto set = [&](cnnlNmsDescAttribute_t key, auto value) {
        check(cnnlSetNmsDescAttr(raw, key, &value, sizeof(value)));
    };
    set(CNNL_NMS_DESC_IOU_THRESHOLD, threshold);
    set(CNNL_NMS_DESC_MAX_OUTPUT_SIZE, limit);
    set(CNNL_NMS_DESC_CONFIDENCE_THRESHOLD, 0.f);
    set(CNNL_NMS_DESC_OUTPUT_MODE, CNNL_NMS_OUTPUT_TARGET_BATCH_AND_CLASS);
    // CNNL writes (batch, class, position) triples in group order.
    auto res = at::empty({boxes.size(0)*scores.size(1)*limit, 3}, boxes.options().dtype(at::kInt));
    auto count = at::empty({1}, res.options());
    auto b = descriptor(boxes, CNNL_DTYPE_FLOAT);
    auto s = descriptor(scores, CNNL_DTYPE_FLOAT);
    auto o = descriptor(res, CNNL_DTYPE_INT32);
    size_t size = 0;
    check(cnnlGetNmsWorkspaceSize_v4(handle, raw, b.get(), s.get(), &size));
    auto tmp = at::empty({static_cast<int64_t>(size)}, boxes.options().dtype(at::kByte));
    check(cnnlNms_v2(handle, raw, b.get(), boxes.data_ptr(), s.get(), scores.data_ptr(),
                     tmp.data_ptr(), size, o.get(), res.data_ptr(), count.data_ptr()));
    return res.narrow(0, 0, count.item<int>());
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped_nms", &grouped_nms);
}
