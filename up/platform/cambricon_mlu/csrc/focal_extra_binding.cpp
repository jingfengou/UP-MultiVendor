#include "sdk.h"

namespace up::mlu {

void launch_focal_extra(const void*, const void*, bool, bool, const float*, float,
                         const int*, int, const float*, float*, float*, void*,
                         int, int, float, float, cnrtQueue_t);

namespace {
at::Tensor focal_extra(const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& norm,
                        float gamma, float alpha, const std::optional<at::Tensor>& table,
                        const std::optional<at::Tensor>& grad) {
  on_device(labels, logits);
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) > 0 && logits.size(1) <= 4096 &&
              logits.size(0) <= INT32_MAX && labels.dim() == 1 && labels.size(0) == logits.size(0) &&
              (logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kHalf) &&
              (labels.scalar_type() == at::kInt || labels.scalar_type() == at::kLong),
              "invalid native focal logits/labels");
  TORCH_CHECK(norm.numel() == 1 && norm.scalar_type() == at::kFloat &&
              (norm.device().is_cpu() || norm.device() == logits.device()),
              "native focal requires a float32 scalar normalizer");
  const c10::DeviceGuard guard(logits.device());
  auto queue = current_queue(logits);
  auto x = pack(logits, queue), y = pack(labels, queue);
  auto out = at::empty(grad ? logits.sizes() : at::IntArrayRef({1}),
                       logits.options().dtype(grad ? logits.scalar_type() : at::kFloat));
  if (grad && !out.numel()) return out;
  at::Tensor packed;
  if (table) {
    on_device(*table, logits);
    TORCH_CHECK(table->scalar_type() == at::kInt && table->numel() > 0 && table->numel() <= 4096,
                "native Cross Focal requires an int32 exclusion table with 1 to 4096 elements");
    packed = pack(*table, queue);
  }
  if (grad) {
    on_device(*grad, logits);
    TORCH_CHECK(grad->numel() == 1 && grad->scalar_type() == at::kFloat,
                "native focal expected a float32 scalar upstream gradient");
  }
  auto partial = grad ? at::Tensor() : at::empty({32}, out.options());
  launch_focal_extra(
      x.const_data_ptr(), y.const_data_ptr(), x.scalar_type() == at::kHalf, y.scalar_type() == at::kLong,
      norm.device().is_cpu() ? nullptr : norm.const_data_ptr<float>(),
      norm.device().is_cpu() ? *norm.const_data_ptr<float>() : 0.0f,
      table ? packed.const_data_ptr<int>() : nullptr, table ? packed.numel() : 0,
      grad ? grad->const_data_ptr<float>() : nullptr, grad ? nullptr : partial.mutable_data_ptr<float>(),
      grad ? nullptr : out.mutable_data_ptr<float>(), grad ? out.mutable_data_ptr() : nullptr,
      x.size(0), x.size(1), gamma, alpha, queue);
  UP_SDK(cnrtGetLastError());
  return out;
}
}  // namespace

void bind_focal_extra(module_& module) {
  module.def("focal_extra", &focal_extra);
}

}  // namespace up::mlu

