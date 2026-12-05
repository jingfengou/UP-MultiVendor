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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("naive_nms", &naive_nms, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("overlap", &overlap, pybind11::call_guard<pybind11::gil_scoped_release>());
}
