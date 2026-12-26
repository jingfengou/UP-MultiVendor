#pragma once

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <cnnl.h>
#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <mlu_op.h>
#include <torch/csrc/utils/pybind.h>

#include <array>
#include <cstdint>
#include <map>

namespace up::mlu {

#define UP_SDK(call)                                                                   \
  do {                                                                                 \
    const auto status = (call);                                                        \
    TORCH_CHECK(static_cast<int>(status) == 0, #call, " failed with status ", status);   \
  } while (false)

template <typename T, auto Create, auto Destroy>
class Resource {
 public:
  Resource() { UP_SDK(Create(&value_)); }
  ~Resource() { Destroy(value_); }
  Resource(const Resource&) = delete;
  Resource& operator=(const Resource&) = delete;
  operator T() const { return value_; }

 private:
  T value_{};
};

using MluHandle = Resource<mluOpHandle_t, mluOpCreate, mluOpDestroy>;
using CnnlHandle = Resource<cnnlHandle_t, cnnlCreate, cnnlDestroy>;
using MluDescriptor =
    Resource<mluOpTensorDescriptor_t, mluOpCreateTensorDescriptor, mluOpDestroyTensorDescriptor>;
using CnnlDescriptor =
    Resource<cnnlTensorDescriptor_t, cnnlCreateTensorDescriptor, cnnlDestroyTensorDescriptor>;

inline cnrtQueue_t current_queue(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, "MLU input required");
  return torch_mlu::getCurrentMLUStream(tensor.get_device()).stream();
}

inline void on_device(const at::Tensor& tensor, const at::Tensor& reference) {
  TORCH_CHECK(tensor.device() == reference.device(), "expected inputs on the same MLU");
}

inline mluOpDataType_t mlu_dtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat: return MLUOP_DTYPE_FLOAT;
    case at::kHalf: return MLUOP_DTYPE_HALF;
    case at::kInt: return MLUOP_DTYPE_INT32;
    default: TORCH_CHECK(false, "unsupported MLU-OPS dtype: ", type);
  }
}

class Desc : public MluDescriptor {
 public:
  explicit Desc(const at::Tensor& tensor, mluOpTensorLayout_t layout = MLUOP_LAYOUT_ARRAY) {
    UP_SDK(mluOpSetTensorDescriptor_v2(*this, layout, mlu_dtype(tensor.scalar_type()),
                                      tensor.dim(), tensor.sizes().data()));
  }
};

struct StridedShape {
  int64_t size[5];
  int64_t stride[5];
  int rank;
};

void launch_pack(const void* source, void* destination, int64_t count, StridedShape shape,
                 int bytes, bool cast_to_float, bool cast_to_half, cnrtQueue_t queue);

inline cnnlHandle_t cnnl_handle(cnrtQueue_t queue, int device) {
  thread_local std::map<int, CnnlHandle> handles;
  auto [it, inserted] = handles.try_emplace(device);
  cnnlHandle_t handle = it->second;
  UP_SDK(cnnlSetQueue(handle, queue));
  return handle;
}

inline cnnlDataType_t cnnl_dtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat: return CNNL_DTYPE_FLOAT;
    case at::kHalf: return CNNL_DTYPE_HALF;
    case at::kInt: return CNNL_DTYPE_INT32;
    default: TORCH_CHECK(false, "unsupported CNNL dtype: ", type);
  }
}

class CnnlDesc : public CnnlDescriptor {
 public:
  explicit CnnlDesc(const at::Tensor& tensor, cnnlTensorLayout_t layout = CNNL_LAYOUT_ARRAY) {
    UP_SDK(cnnlSetTensorDescriptor_v2(*this, layout, cnnl_dtype(tensor.scalar_type()),
                                      tensor.dim(), tensor.sizes().data()));
  }
};

inline bool pack_broadcast_scalar(const at::Tensor& input, const at::Tensor& output,
                                  cnrtQueue_t queue) {
  if (input.scalar_type() != output.scalar_type() ||
      (input.scalar_type() != at::kFloat && input.scalar_type() != at::kHalf)) return false;
  for (int i = 0; i < input.dim(); ++i) {
    if (input.size(i) > 1 && input.stride(i) != 0) return false;
  }
  const CnnlDesc out(output);
  UP_SDK(cnnlFill_v3(cnnl_handle(queue, input.get_device()), CNNL_POINTER_MODE_DEVICE,
                     input.const_data_ptr(), out, output.data_ptr()));
  return true;
}

inline bool pack_channels_last(const at::Tensor& input, const at::Tensor& output,
                               cnrtQueue_t queue) {
  if (input.dim() != 4 || input.scalar_type() != output.scalar_type() ||
      (input.scalar_type() != at::kFloat && input.scalar_type() != at::kHalf)) {
    return false;
  }
  const auto nchw = input.permute({0, 3, 1, 2});
  if (!nchw.is_contiguous()) return false;
  auto handle = cnnl_handle(queue, input.get_device());
  CnnlDescriptor x, y;
  const auto dtype = input.scalar_type() == at::kFloat ? CNNL_DTYPE_FLOAT : CNNL_DTYPE_HALF;
  UP_SDK(cnnlSetTensorDescriptor_v2(x, CNNL_LAYOUT_ARRAY, dtype, 4, nchw.sizes().data()));
  UP_SDK(cnnlSetTensorDescriptor_v2(y, CNNL_LAYOUT_ARRAY, dtype, 4, output.sizes().data()));
  Resource<cnnlTransposeDescriptor_t, cnnlCreateTransposeDescriptor,
           cnnlDestroyTransposeDescriptor> transpose;
  const int axes[] = {0, 2, 3, 1};
  UP_SDK(cnnlSetTransposeDescriptor(transpose, 4, axes));
  size_t bytes = 0;
  UP_SDK(cnnlGetTransposeWorkspaceSize(handle, x, transpose, &bytes));
  auto workspace = at::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
  UP_SDK(cnnlTranspose_v2(handle, transpose, x, input.const_data_ptr(), y, output.data_ptr(),
                          bytes ? workspace.mutable_data_ptr() : nullptr, bytes));
  return true;
}

inline at::Tensor pack(const at::Tensor& tensor, at::ScalarType dtype, cnrtQueue_t queue) {
  if (tensor.is_contiguous() && dtype == tensor.scalar_type()) {
    return tensor;
  }
  TORCH_CHECK(tensor.dim() <= 5, "native layout conversion supports at most five dimensions");
  const bool cast_to_float = dtype == at::kFloat && tensor.scalar_type() == at::kHalf;
  const bool cast_to_half = dtype == at::kHalf && tensor.scalar_type() == at::kFloat;
  TORCH_CHECK(dtype == tensor.scalar_type() || cast_to_float || cast_to_half,
              "unsupported native layout dtype conversion");
  auto result = at::empty(tensor.sizes(), tensor.options().dtype(dtype));
  if (result.numel() && !pack_broadcast_scalar(tensor, result, queue) &&
      !pack_channels_last(tensor, result, queue)) {
    StridedShape shape{};
    shape.rank = tensor.dim();
    for (int i = 0; i < shape.rank; ++i) {
      shape.size[i] = tensor.size(i);
      shape.stride[i] = tensor.stride(i);
    }
    launch_pack(tensor.const_data_ptr(), result.mutable_data_ptr(), tensor.numel(), shape,
                tensor.element_size(), cast_to_float, cast_to_half, queue);
    UP_SDK(cnrtGetLastError());
  }
  return result;
}

inline at::Tensor pack(const at::Tensor& tensor, cnrtQueue_t queue) {
  return pack(tensor, tensor.scalar_type(), queue);
}

inline void fill_bytes(const at::Tensor& tensor, int value, cnrtQueue_t queue) {
  if (tensor.numel()) {
    UP_SDK(cnrtMemsetAsync(tensor.data_ptr(), value, tensor.nbytes(), queue));
  }
}

inline at::Tensor workspace(const at::Tensor& tensor, size_t bytes) {
  return at::empty({static_cast<int64_t>(bytes)}, tensor.options().dtype(at::kByte));
}

inline void* data_or_null(at::Tensor& buffer) {
  return buffer.numel() ? buffer.mutable_data_ptr() : nullptr;
}

using pybind11::module_;
void bind_regions(module_& module);
void bind_geometry(module_& module);
void bind_focal_extra(module_& module);

}  // namespace up::mlu

