#include "sdk.h"

namespace up::mlu {
void launch_query(const float*, const float*, float*, int*, int, int, int, cnrtQueue_t);
void launch_roipoint(const float*, const float*, const float*, float*, int*, int*,
                     int, int, int, int, int, float, float, float, cnrtQueue_t);
void launch_voxel_assignment(const float*, const float*, int*, int, int, int, int, int, int, cnrtQueue_t);
void launch_voxel_reduce(const float*, const int*, int*, float*, int64_t, int, int, bool, bool, cnrtQueue_t);
void launch_bev_extract(const float*, const int*, float*, float*, int, bool, cnrtQueue_t);
void launch_remap(const int*, const int*, int64_t*, int, cnrtQueue_t);
void launch_iou3d(const float*, const float*, const float*, const float*, float*, float*, float*,
                   int, int, cnrtQueue_t);

namespace {

void float_shape(const at::Tensor& tensor, int rank, int width) {
  TORCH_CHECK(tensor.scalar_type() == at::kFloat && tensor.dim() == rank &&
                  (width == -1 || tensor.size(-1) == width) && tensor.numel() <= INT32_MAX,
              "invalid native 3D input shape/dtype");
}

at::Tensor bev_iou(const at::Tensor& a, const at::Tensor& b) {
  on_device(b, a);
  float_shape(a, 2, 7);
  float_shape(b, 2, 7);
  const c10::DeviceGuard guard(a.device());
  auto queue = current_queue(a);
  auto out = at::empty({a.size(0), b.size(0)}, a.options());
  if (!out.numel()) return out;
  auto x = pack(a, queue), y = pack(b, queue);
  auto p = at::empty({x.size(0), 5}, x.options());
  auto q = at::empty({y.size(0), 5}, y.options());
  launch_bev_extract(x.const_data_ptr<float>(), nullptr, p.mutable_data_ptr<float>(), nullptr,
                      x.size(0), false, queue);
  launch_bev_extract(y.const_data_ptr<float>(), nullptr, q.mutable_data_ptr<float>(), nullptr,
                      y.size(0), false, queue);
  UP_SDK(cnrtGetLastError());
  MluHandle handle;
  UP_SDK(mluOpSetQueue(handle, queue));
  const Desc pd(p), qd(q), od(out);
  UP_SDK(mluOpBoxIouRotated(handle, 0, false, pd, p.const_data_ptr(), qd, q.const_data_ptr(),
                            od, out.mutable_data_ptr()));
  return out;
}

std::vector<at::Tensor> iou3d(const at::Tensor& a, const at::Tensor& b,
                              const std::optional<at::Tensor>& saved_bev,
                              const std::optional<at::Tensor>& grad, bool need_a, bool need_b) {
  const c10::DeviceGuard guard(a.device());
  auto queue = current_queue(a);
  auto x = pack(a, queue), y = pack(b, queue);
  auto bev = saved_bev ? *saved_bev : bev_iou(x, y);
  auto first = grad ? (need_a ? at::empty(a.sizes(), a.options()) : at::Tensor())
                    : at::empty(bev.sizes(), bev.options());
  auto second = grad ? (need_b ? at::empty(b.sizes(), b.options()) : at::Tensor()) : bev;
  if (grad) {
    if (first.defined()) fill_bytes(first, 0, queue);
    if (second.defined()) fill_bytes(second, 0, queue);
  }
  if (bev.numel()) {
    auto upstream = grad ? pack(*grad, queue) : at::Tensor();
    launch_iou3d(x.const_data_ptr<float>(), y.const_data_ptr<float>(), bev.const_data_ptr<float>(),
                 grad ? upstream.const_data_ptr<float>() : nullptr,
                 grad ? nullptr : first.mutable_data_ptr<float>(),
                 grad && first.defined() ? first.mutable_data_ptr<float>() : nullptr,
                 grad && second.defined() ? second.mutable_data_ptr<float>() : nullptr,
                 x.size(0), y.size(0), queue);
    UP_SDK(cnrtGetLastError());
  }
  return {first, second};
}

class CDesc : public CnnlDescriptor {
 public:
  explicit CDesc(const at::Tensor& t) {
    const auto dtype = t.scalar_type() == at::kFloat ? CNNL_DTYPE_FLOAT : CNNL_DTYPE_INT32;
    UP_SDK(cnnlSetTensorDescriptor_v2(*this, CNNL_LAYOUT_ARRAY, dtype, t.dim(), t.sizes().data()));
  }
};

at::Tensor nms3d(const at::Tensor& boxes, const at::Tensor& scores, float threshold,
                  int64_t limit, bool normal) {
  on_device(scores, boxes);
  float_shape(boxes, 2, 7);
  float_shape(scores, 1, -1);
  TORCH_CHECK(boxes.size(0) == scores.size(0), "3D NMS needs one score per box");
  const c10::DeviceGuard guard(boxes.device());
  auto queue = current_queue(boxes);
  const auto size = limit < 0 ? boxes.size(0) : std::min(limit, boxes.size(0));
  auto output = at::empty({size}, boxes.options().dtype(at::kLong));
  if (!size) return output;
  auto x = pack(boxes, queue);
  auto s = pack(scores, queue);
  auto top = at::empty({size}, scores.options());
  auto order = at::empty({size}, scores.options().dtype(at::kInt));
  CnnlHandle cnnl;
  UP_SDK(cnnlSetQueue(cnnl, queue));
  const CDesc sd(s), td(top), iod(order);
  size_t bytes = 0;
  UP_SDK(cnnlGetTopKTensorWorkspaceSize(cnnl, sd, size, 0, true, td, iod, &bytes));
  auto sort_workspace = workspace(boxes, bytes);
  UP_SDK(cnnlTopKTensor_v3(cnnl, sd, s.const_data_ptr(), size, 0, true, true, true,
                           data_or_null(sort_workspace), bytes, td, top.mutable_data_ptr(),
                           iod, order.mutable_data_ptr()));
  auto planar = at::empty({size, 5}, boxes.options());
  launch_bev_extract(x.const_data_ptr<float>(), order.const_data_ptr<int>(), planar.mutable_data_ptr<float>(),
                      top.mutable_data_ptr<float>(), size, normal, queue);
  UP_SDK(cnrtGetLastError());
  MluHandle handle;
  UP_SDK(mluOpSetQueue(handle, queue));
  auto kept = at::empty({size}, boxes.options().dtype(at::kInt));
  auto count = at::empty({1}, boxes.options().dtype(at::kInt));
  const Desc pd(planar), rd(top), kd(kept);
  UP_SDK(mluOpGetNmsRotatedWorkspaceSize(handle, pd, &bytes));
  auto nms_workspace = workspace(boxes, bytes);
  UP_SDK(mluOpNmsRotated(handle, threshold, pd, planar.const_data_ptr(), rd, top.const_data_ptr(),
                        data_or_null(nms_workspace), bytes, kd, kept.mutable_data_ptr(),
                        count.mutable_data_ptr<int>()));
  UP_SDK(cnrtQueueSync(queue));
  int length = 0;
  UP_SDK(cnrtMemcpy(&length, count.mutable_data_ptr(), sizeof(length), cnrtMemcpyDevToHost));
  TORCH_CHECK(length >= 0 && length <= size, "invalid MLU 3D NMS count");
  if (length) {
    launch_remap(order.const_data_ptr<int>(), kept.const_data_ptr<int>(),
                 output.mutable_data_ptr<int64_t>(), length, queue);
    UP_SDK(cnrtGetLastError());
  }
  return output.narrow(0, 0, length);
}

at::Tensor points_in_boxes(const at::Tensor& points, const at::Tensor& boxes) {
  on_device(boxes, points);
  float_shape(points, 3, 3);
  float_shape(boxes, 3, 7);
  TORCH_CHECK(points.size(0) == boxes.size(0), "point and box batch sizes differ");
  const c10::DeviceGuard guard(points.device());
  auto queue = current_queue(points);
  auto out = at::empty({points.size(0), points.size(1)}, points.options().dtype(at::kInt));
  if (!out.numel()) return out;
  if (!boxes.size(1)) {
    fill_bytes(out, -1, queue);
    return out;
  }
  auto p = pack(points, queue), b = pack(boxes, queue);
  auto scratch = at::empty({boxes.size(0), boxes.size(1), 8}, boxes.options());
  launch_query(p.const_data_ptr<float>(), b.const_data_ptr<float>(), scratch.mutable_data_ptr<float>(),
               out.mutable_data_ptr<int>(), points.size(0), points.size(1), boxes.size(1), queue);
  UP_SDK(cnrtGetLastError());
  return out;
}

std::tuple<at::Tensor, at::Tensor> roipoint(
    const at::Tensor& points, const at::Tensor& features, const at::Tensor& boxes,
    std::array<float, 3> extra, int samples) {
  on_device(features, points);
  on_device(boxes, points);
  float_shape(points, 3, 3);
  float_shape(features, 3, -1);
  float_shape(boxes, 3, 7);
  TORCH_CHECK(samples > 0 && points.size(0) == boxes.size(0) &&
              points.size(0) == features.size(0) && points.size(1) == features.size(1),
              "invalid native RoIPoint dimensions");
  const c10::DeviceGuard guard(points.device());
  auto queue = current_queue(points);
  auto out = at::empty({points.size(0), boxes.size(1), samples, features.size(2) + 3}, points.options());
  auto empty = at::empty({points.size(0), boxes.size(1)}, points.options().dtype(at::kInt));
  if (!out.numel()) return {out, empty};
  auto p = pack(points, queue), f = pack(features, queue), b = pack(boxes, queue);
  auto indices = at::empty({points.size(0), boxes.size(1), samples}, empty.options());
  launch_roipoint(p.const_data_ptr<float>(), f.const_data_ptr<float>(), b.const_data_ptr<float>(),
                  out.mutable_data_ptr<float>(), empty.mutable_data_ptr<int>(), indices.mutable_data_ptr<int>(),
                  points.size(0), points.size(1), boxes.size(1), features.size(2), samples,
                  extra[0], extra[1], extra[2], queue);
  UP_SDK(cnrtGetLastError());
  return {out, empty};
}

std::vector<at::Tensor> roiaware(
    const at::Tensor& rois, const at::Tensor& points, const at::Tensor& features,
    std::array<int, 3> size, int capacity, bool maximum, const std::optional<at::Tensor>& grad,
    const std::optional<at::Tensor>& saved_slots, const std::optional<at::Tensor>& saved_argmax) {
  on_device(rois, features);
  on_device(points, features);
  float_shape(rois, 2, 7);
  float_shape(points, 2, 3);
  float_shape(features, 2, -1);
  TORCH_CHECK(points.size(0) == features.size(0) && size[0] > 0 && size[1] > 0 && size[2] > 0,
              "invalid native RoIAware dimensions");
  const c10::DeviceGuard guard(features.device());
  auto queue = current_queue(features);
  const auto channels = features.size(1);
  const at::DimVector pooled_shape{rois.size(0), size[0], size[1], size[2], channels};
  auto out = at::empty(grad ? features.sizes() : at::IntArrayRef(pooled_shape), features.options());
  if (capacity <= 1 || !rois.size(0) || !points.size(0) || !channels) {
    fill_bytes(out, 0, queue);
    return {out, at::Tensor(), at::Tensor()};
  }
  auto slots = saved_slots ? *saved_slots : at::empty(
      {rois.size(0), size[0], size[1], size[2], capacity}, features.options().dtype(at::kInt));
  auto argmax = saved_argmax ? *saved_argmax : at::empty(maximum ? at::IntArrayRef(pooled_shape)
      : at::IntArrayRef({0}), features.options().dtype(at::kInt));
  auto values = grad ? pack(*grad, queue) : pack(features, queue);
  if (!grad) {
    auto r = pack(rois, queue), p = pack(points, queue);
    fill_bytes(slots, 0, queue);
    launch_voxel_assignment(r.const_data_ptr<float>(), p.const_data_ptr<float>(),
                            slots.mutable_data_ptr<int>(), rois.size(0), points.size(0),
                            size[0], size[1], size[2], capacity, queue);
  } else {
    fill_bytes(out, 0, queue);
  }
  launch_voxel_reduce(values.const_data_ptr<float>(), slots.const_data_ptr<int>(), argmax.mutable_data_ptr<int>(),
                      out.mutable_data_ptr<float>(), grad ? values.numel() : out.numel(), channels,
                      capacity, grad.has_value(), maximum, queue);
  UP_SDK(cnrtGetLastError());
  return {out, slots, argmax};
}

}  // namespace

void bind_geometry(module_& module) {
  module.def("bev_iou", &bev_iou);
  module.def("iou3d", &iou3d);
  module.def("nms3d", &nms3d);
  module.def("points_in_boxes", &points_in_boxes);
  module.def("roiaware", &roiaware);
  module.def("roipoint", &roipoint);
}

}  // namespace up::mlu

