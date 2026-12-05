#include "sdk.h"

namespace up::mlu {
void launch_psroi(const void*, const void*, const int*, const void*, void*, float*, int*, int, int,
                   int64_t, int, int, int, float, int, bool, bool, cnrtQueue_t);

std::tuple<at::Tensor, at::Tensor> psroi(
    const at::Tensor& features, const at::Tensor& rois, int group, float scale,
    int channels, int ratio, bool align, const std::optional<at::Tensor>& bounds, const std::optional<at::Tensor>& grad,
    const std::optional<at::Tensor>& saved) {
  on_device(rois, features);
  const auto dtype = features.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf, "native PSRoI supports FP32 and FP16");
  TORCH_CHECK(group > 0 && channels > 0 && features.dim() == 4 &&
              features.size(1) == static_cast<int64_t>(channels) * group * group &&
              features.size(2) > 0 && features.size(3) > 0 &&
              rois.dim() == 2 && rois.size(1) == 5, "invalid native PSRoI dimensions");
  if (!align) {
    TORCH_CHECK(bounds && bounds->device() == features.device() && bounds->scalar_type() == at::kInt &&
                bounds->is_contiguous() && bounds->sizes() == at::IntArrayRef({rois.size(0), group, 4}),
                "expected contiguous PSRoI bin boundaries [N, group, 4]");
  }
  const c10::DeviceGuard guard(features.device());
  auto queue = current_queue(features);
  const auto count = rois.size(0) * features.size(1);
  const at::DimVector shape{rois.size(0), channels, group, group};
  auto output = at::empty(grad ? features.sizes() : at::IntArrayRef(shape),
                          features.options().dtype(grad ? at::kFloat : dtype));
  auto mapping = saved ? *saved : at::empty(align ? count : 0, features.options().dtype(at::kInt));
  if (grad) fill_bytes(output, 0, queue);
  if (count) {
    auto boxes = pack(rois, dtype, queue);
    auto values = grad ? pack(*grad, queue) : pack(features, queue);
    launch_psroi(grad ? nullptr : values.const_data_ptr(), boxes.const_data_ptr(),
                 bounds ? bounds->const_data_ptr<int>() : nullptr,
                 grad ? values.const_data_ptr() : nullptr, grad ? nullptr : output.mutable_data_ptr(),
                 grad ? output.mutable_data_ptr<float>() : nullptr, mapping.mutable_data_ptr<int>(),
                 features.size(0), features.size(1), count, group, features.size(3), features.size(2),
                 scale, ratio, align, dtype == at::kHalf, queue);
    UP_SDK(cnrtGetLastError());
  }
  return {grad ? pack(output, dtype, queue) : output, mapping};
}

void bind_regions(module_& module) {
  module.def("psroi", &psroi);
}

}  // namespace up::mlu
