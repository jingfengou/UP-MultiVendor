#include "sdk.h"

void launch_nms_select(const uint32_t*, int64_t*, int*, int, cnrtQueue_t);

namespace up::mlu {
void launch_query(const float*, const float*, float*, int*, int, int, int, cnrtQueue_t);
void launch_roipoint(const float*, const float*, const float*, float*, int*, int*,
                     int, int, int, int, int, float, float, float, cnrtQueue_t);
void launch_voxel_assignment(const float*, const float*, int*, int, int, int, int, int, int, cnrtQueue_t);
void launch_voxel_reduce(const float*, const int*, int*, float*, int64_t, int, int, bool, bool, cnrtQueue_t);
void launch_prepare_boxes(const float*, float*, int, cnrtQueue_t);
void launch_pair_area(const float*, const float*, float*, int, int, bool, cnrtQueue_t);
void launch_box_masks(const float*, uint32_t*, int, float, bool, cnrtQueue_t);
void launch_iou3d(const float*, const float*, const float*, const float*, float*, float*, float*,
                   int, int, cnrtQueue_t);

namespace {

void float_shape(const at::Tensor& tensor, int rank, int width) {
  TORCH_CHECK(tensor.scalar_type() == at::kFloat && tensor.dim() == rank &&
                  (width == -1 || tensor.size(-1) == width) && tensor.numel() <= INT32_MAX,
              "invalid native 3D input shape/dtype");
}

at::Tensor prepare_boxes(const at::Tensor& boxes, cnrtQueue_t queue) {
  auto x = pack(boxes, queue);
  auto prepared = at::empty({boxes.size(0), 16}, boxes.options());
  launch_prepare_boxes(x.const_data_ptr<float>(), prepared.mutable_data_ptr<float>(), boxes.size(0), queue);
  UP_SDK(cnrtGetLastError());
  return prepared;
}

at::Tensor bev_pairs(const at::Tensor& a, const at::Tensor& b, bool normalized) {
  on_device(b, a);
  float_shape(a, 2, 7);
  float_shape(b, 2, 7);
  const c10::DeviceGuard guard(a.device());
  auto queue = current_queue(a);
  auto out = at::empty({a.size(0), b.size(0)}, a.options());
  if (!out.numel()) return out;
  auto x = prepare_boxes(a, queue), y = prepare_boxes(b, queue);
  launch_pair_area(x.const_data_ptr<float>(), y.const_data_ptr<float>(), out.mutable_data_ptr<float>(),
                   a.size(0), b.size(0), normalized, queue);
  UP_SDK(cnrtGetLastError());
  return out;
}

std::vector<at::Tensor> iou3d(const at::Tensor& a, const at::Tensor& b,
                              const std::optional<at::Tensor>& saved_bev,
                              const std::optional<at::Tensor>& grad, bool need_a, bool need_b) {
  const c10::DeviceGuard guard(a.device());
  auto queue = current_queue(a);
  auto x = pack(a, queue), y = pack(b, queue);
  auto bev = saved_bev ? *saved_bev : bev_pairs(x, y, false);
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

// The Python caller supplies boxes in the same score order as the Torch reference.
at::Tensor nms3d(const at::Tensor& boxes, float threshold, bool normal) {
  float_shape(boxes, 2, 7);
  const int size = boxes.size(0);
  TORCH_CHECK(size <= 32768, "native NMS supports up to 32768 sorted boxes");
  const c10::DeviceGuard guard(boxes.device());
  auto queue = current_queue(boxes);
  auto output = at::empty({size}, boxes.options().dtype(at::kLong));
  if (!size) return output;
  auto x = prepare_boxes(boxes, queue);
  auto masks = at::empty({size, (size + 31) / 32}, boxes.options().dtype(at::kInt));
  auto count = at::empty({1}, masks.options());
  auto data = reinterpret_cast<uint32_t*>(masks.mutable_data_ptr<int>());
  launch_box_masks(x.const_data_ptr<float>(), data, size, threshold, normal, queue);
  UP_SDK(cnrtGetLastError());
  launch_nms_select(data, output.mutable_data_ptr<int64_t>(), count.mutable_data_ptr<int>(), size, queue);
  UP_SDK(cnrtGetLastError());
  UP_SDK(cnrtQueueSync(queue));
  int length = 0;
  UP_SDK(cnrtMemcpy(&length, count.mutable_data_ptr<int>(), sizeof(length), cnrtMemcpyDevToHost));
  TORCH_CHECK(length >= 0 && length <= size, "invalid MLU 3D NMS count");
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
  module.def("bev_iou", [](const at::Tensor& a, const at::Tensor& b) { return bev_pairs(a, b, true); });
  module.def("iou3d", &iou3d);
  module.def("nms3d", &nms3d);
  module.def("points_in_boxes", &points_in_boxes);
  module.def("roiaware", &roiaware);
  module.def("roipoint", &roipoint);
}

}  // namespace up::mlu
