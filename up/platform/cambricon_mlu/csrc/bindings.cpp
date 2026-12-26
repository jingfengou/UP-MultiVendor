#include "sdk.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <torch/csrc/utils/pybind.h>

void launch_overlap(
    const float* a, const float* b, float* output, int rows, int cols,
    int64_t a_row_stride, int64_t a_col_stride, int64_t b_row_stride,
    int64_t b_col_stride, int mode, cnrtQueue_t queue);

void launch_nms(
    const void* boxes, bool half_precision, uint32_t* masks, int64_t* output,
    int* count, int size, int64_t row_stride, int64_t column_stride,
    float threshold, int offset, cnrtQueue_t queue);

void launch_focal(
    const void* logits, const void* labels, bool half_logits, bool long_labels,
    const float* normalizer, float host_weight, const float* upstream,
    float* partial, float* loss, void* gradient, int64_t size, int classes,
    int64_t logit_row, int64_t logit_col, int64_t label_stride, int64_t grad_row,
    int64_t grad_col, float gamma, float alpha, bool reduce, cnrtQueue_t queue);

namespace {

at::Tensor overlap(const at::Tensor& a, const at::Tensor& b, int mode) {
  TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1 &&
                  a.device() == b.device(),
              "native overlap requires inputs on the same MLU");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
              "native overlap requires float32 boxes");
  TORCH_CHECK(mode >= 0 && mode <= 2, "invalid overlap mode");
  const c10::DeviceGuard guard(a.device());
  if (a.numel() == 0 || b.numel() == 0) {
    return at::empty({0}, a.options());
  }
  TORCH_CHECK(a.dim() == 2 && a.size(1) >= 4 &&
                  b.dim() == 2 && b.size(1) >= 4,
              "native overlap requires box arrays with at least four columns");
  TORCH_CHECK(a.size(0) <= INT32_MAX && b.size(0) < INT32_MAX - 1024,
              "native overlap box count exceeds the supported range");
  auto output = at::empty({a.size(0), b.size(0)}, a.options());
  launch_overlap(
      a.const_data_ptr<float>(), b.const_data_ptr<float>(),
      output.mutable_data_ptr<float>(), a.size(0), b.size(0),
      a.stride(0), a.stride(1), b.stride(0), b.stride(1), mode,
      torch_mlu::getCurrentMLUStream(a.get_device()).stream());
  const auto status = cnrtGetLastError();
  TORCH_CHECK(status == cnrtSuccess, "native overlap launch failed, CNRT error ", status);
  return output;
}

at::Tensor naive_nms(const at::Tensor& dets, float threshold, int offset) {
  TORCH_CHECK(dets.device().type() == c10::DeviceType::PrivateUse1,
              "native naive_nms requires MLU boxes");
  TORCH_CHECK(dets.dim() == 2 && dets.size(1) == 5 && (offset == 0 || offset == 1),
              "native naive_nms requires [N,5] boxes and offset 0 or 1");
  TORCH_CHECK(dets.scalar_type() == at::kFloat || dets.scalar_type() == at::kHalf,
              "native naive_nms supports float32 and float16");
  const auto size = dets.size(0);
  TORCH_CHECK(size <= 32768, "native naive_nms supports up to 32768 boxes");
  const c10::DeviceGuard guard(dets.device());
  auto keep = at::empty({size}, dets.options().dtype(at::kLong));
  if (size == 0) {
    return keep;
  }
  auto masks = at::empty({size, (size + 31) / 32}, dets.options().dtype(at::kInt));
  auto count = at::empty({1}, dets.options().dtype(at::kInt));
  const auto queue = torch_mlu::getCurrentMLUStream(dets.get_device()).stream();
  launch_nms(
      dets.const_data_ptr(), dets.scalar_type() == at::kHalf,
      reinterpret_cast<uint32_t*>(masks.mutable_data_ptr<int>()),
      keep.mutable_data_ptr<int64_t>(), count.mutable_data_ptr<int>(), size,
      dets.stride(0), dets.stride(1), threshold, offset, queue);
  auto status = cnrtGetLastError();
  TORCH_CHECK(status == cnrtSuccess, "native naive_nms launch failed, CNRT error ", status);

  // The public result shape depends on the device-computed count.
  status = cnrtQueueSync(queue);
  TORCH_CHECK(status == cnrtSuccess, "native naive_nms execution failed, CNRT error ", status);
  int kept = 0;
  status = cnrtMemcpy(&kept, count.mutable_data_ptr(), sizeof(kept), cnrtMemcpyDevToHost);
  TORCH_CHECK(status == cnrtSuccess && kept >= 0 && kept <= size,
              "native naive_nms count read failed, CNRT error ", status);
  return keep.narrow(0, 0, kept);
}

at::Tensor focal(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& weight,
    float gamma, float alpha, bool reduce, const std::optional<at::Tensor>& upstream) {
  TORCH_CHECK(logits.device().type() == c10::DeviceType::PrivateUse1 &&
                  logits.device() == labels.device(),
              "native focal requires logits and labels on the same MLU");
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) > 0 && logits.size(1) <= INT32_MAX &&
                  labels.dim() == 1 && labels.size(0) == logits.size(0),
              "native focal requires logits [N,C] and labels [N]");
  TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kHalf,
              "native focal supports float32 and float16 logits");
  TORCH_CHECK(labels.scalar_type() == at::kInt || labels.scalar_type() == at::kLong,
              "native focal requires int32 or int64 labels");
  TORCH_CHECK(weight.numel() == 1 && weight.scalar_type() == at::kFloat &&
                  (weight.device() == logits.device() || weight.device().is_cpu()),
              "native focal requires a float32 scalar normalizer on CPU or MLU");
  const bool backward = upstream.has_value();
  const c10::DeviceGuard guard(logits.device());
  auto output = backward ? at::empty(logits.sizes(), logits.options())
                         : at::empty(reduce ? at::IntArrayRef({1}) : logits.sizes(),
                                     logits.options().dtype(at::kFloat));
  if (backward) {
    TORCH_CHECK(upstream->device() == logits.device() && upstream->scalar_type() == at::kFloat &&
                    (reduce ? upstream->sizes() == at::IntArrayRef({1})
                            : upstream->sizes() == logits.sizes()),
                "invalid native focal output gradient");
  }
  if (output.numel() == 0) {
    return output;
  }

  at::Tensor partial;
  if (!backward && reduce) {
    partial = at::empty({32}, output.options());
  }
  const bool host_weight = weight.device().is_cpu();
  const int64_t grad_row = backward && !reduce ? upstream->stride(0) : 0;
  const int64_t grad_col = backward && !reduce ? upstream->stride(1) : 0;
  launch_focal(
      logits.const_data_ptr(), labels.const_data_ptr(), logits.scalar_type() == at::kHalf,
      labels.scalar_type() == at::kLong, host_weight ? nullptr : weight.const_data_ptr<float>(),
      host_weight ? *weight.const_data_ptr<float>() : 0.0f,
      backward ? upstream->const_data_ptr<float>() : nullptr,
      partial.defined() ? partial.mutable_data_ptr<float>() : nullptr,
      backward ? nullptr : output.mutable_data_ptr<float>(),
      backward ? output.mutable_data_ptr() : nullptr,
      logits.numel(), logits.size(1), logits.stride(0), logits.stride(1),
      labels.stride(0), grad_row, grad_col, gamma, alpha, reduce,
      torch_mlu::getCurrentMLUStream(logits.get_device()).stream());
  const auto status = cnrtGetLastError();
  TORCH_CHECK(status == cnrtSuccess, "native focal launch failed, CNRT error ", status);
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  up::mlu::bind_regions(module);
  up::mlu::bind_geometry(module);
  up::mlu::bind_focal_extra(module);
  module.def("naive_nms", &naive_nms, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("focal", &focal, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("overlap", &overlap, pybind11::call_guard<pybind11::gil_scoped_release>());
}
