#include "sdk.h"

namespace up::mlu {
namespace {

using AlignDesc = Resource<cnnlRoiAlignDescriptor_t,
                           cnnlCreateRoiAlignDescriptor,
                           cnnlDestroyRoiAlignDescriptor>;
using DcnDesc = Resource<cnnlDCNDescriptor_t, cnnlCreateDCNDescriptor, cnnlDestroyDCNDescriptor>;

at::Tensor roi_align(const at::Tensor& feature, const at::Tensor& rois, int h, int w,
                     float scale, int sampling, bool aligned,
                     const std::optional<at::Tensor>& grad) {
  on_device(rois, feature);
  TORCH_CHECK(feature.dim() == 4 && rois.dim() == 2 && rois.size(1) == 5 && h > 0 && w > 0,
              "invalid native ROIAlign dimensions");
  const c10::DeviceGuard guard(feature.device());
  auto queue = current_queue(feature);
  auto output = at::empty(
      grad ? at::IntArrayRef({feature.size(0), feature.size(2), feature.size(3), feature.size(1)})
           : at::IntArrayRef({rois.size(0), h, w, feature.size(1)}), feature.options());
  if (rois.size(0) == 0 || output.numel() == 0) {
    fill_bytes(output, 0, queue);
    return output.permute({0, 3, 1, 2});
  }
  auto handle = cnnl_handle(queue, feature.get_device());
  auto boxes = pack(rois, feature.scalar_type(), queue);
  const CnnlDesc bd(boxes), od(output, CNNL_LAYOUT_NHWC);
  constexpr int kAverage = 1;
  if (grad) {
    on_device(*grad, feature);
    auto upstream = pack(grad->permute({0, 2, 3, 1}), queue);
    const CnnlDesc gd(upstream, CNNL_LAYOUT_NHWC);
    UP_SDK(cnnlRoiAlignBackward_v2(
        handle, gd, upstream.const_data_ptr(), bd, boxes.const_data_ptr(),
        nullptr, nullptr, nullptr, nullptr, scale, sampling, aligned, kAverage,
        od, output.mutable_data_ptr()));
  } else {
    AlignDesc descriptor;
    UP_SDK(cnnlSetRoiAlignDescriptor_v2(descriptor, h, w, sampling, scale, kAverage, aligned));
    auto input = pack(feature.permute({0, 2, 3, 1}), queue);
    const CnnlDesc fd(input, CNNL_LAYOUT_NHWC);
    UP_SDK(cnnlRoiAlign_v2(
        handle, descriptor, fd, input.const_data_ptr(), bd, boxes.const_data_ptr(),
        od, output.mutable_data_ptr(), nullptr, nullptr, nullptr, nullptr));
  }
  return output.permute({0, 3, 1, 2});
}

std::vector<at::Tensor> deform_conv(
    const at::Tensor& input, const at::Tensor& offset, const at::Tensor& weight,
    std::array<int, 2> stride, std::array<int, 2> pad, std::array<int, 2> dilation,
    int groups, int deform_groups, const std::optional<at::Tensor>& grad,
    bool need_input, bool need_offset, bool need_weight) {
  on_device(offset, input);
  on_device(weight, input);
  TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && offset.dim() == 4 &&
              input.scalar_type() == offset.scalar_type() && input.scalar_type() == weight.scalar_type(),
              "invalid native DCN tensors");
  TORCH_CHECK(groups > 0 && deform_groups > 0 && stride[0] > 0 && stride[1] > 0 &&
              dilation[0] > 0 && dilation[1] > 0 && pad[0] >= 0 && pad[1] >= 0 &&
              input.size(1) == groups * weight.size(1) && input.size(1) % deform_groups == 0 &&
              weight.size(0) % groups == 0, "invalid native DCN configuration");
  const auto dy = input.size(2) + 2 * pad[0] - dilation[0] * (weight.size(2) - 1) - 1;
  const auto dx = input.size(3) + 2 * pad[1] - dilation[1] * (weight.size(3) - 1) - 1;
  TORCH_CHECK(dy >= 0 && dx >= 0 && offset.size(0) == input.size(0) &&
              offset.size(2) == dy / stride[0] + 1 && offset.size(3) == dx / stride[1] + 1 &&
              offset.size(1) == 2 * deform_groups * weight.size(2) * weight.size(3),
              "invalid native DCN offset size");
  const c10::DeviceGuard guard(input.device());
  auto queue = current_queue(input);
  auto from_nchw = [&](const at::Tensor& t) { return pack(t.permute({0, 2, 3, 1}), queue); };
  auto to_nchw = [](const at::Tensor& t) { return t.permute({0, 3, 1, 2}); };
  auto x = from_nchw(input);
  auto o = from_nchw(offset);
  auto f = from_nchw(weight);
  const CnnlDesc xd(x, CNNL_LAYOUT_NHWC), od(o, CNNL_LAYOUT_NHWC), fd(f, CNNL_LAYOUT_NHWC);
  auto handle = cnnl_handle(queue, input.get_device());
  DcnDesc descriptor;
  const int padding[] = {pad[0], pad[0], pad[1], pad[1]};
  // Neuware requires im2col_step to divide the batch size.
  const int step = input.size(0) % 16 == 0 ? 16 : 1;
  UP_SDK(cnnlSetDCNDescriptor(descriptor, 4, padding, stride.data(), dilation.data(), deform_groups,
                              groups, step, CNNL_DTYPE_FLOAT));
  size_t bytes = 0;
  if (!grad) {
    auto out = at::empty({input.size(0), offset.size(2), offset.size(3), weight.size(0)}, input.options());
    if (!out.numel()) {
      return {to_nchw(out)};
    }
    const CnnlDesc yd(out, CNNL_LAYOUT_NHWC);
    UP_SDK(cnnlGetDCNForwardWorkspaceSize(handle, descriptor, xd, od, nullptr, fd, nullptr, yd, &bytes));
    auto buffer = workspace(input, bytes);
    UP_SDK(cnnlDCNForward(
        handle, descriptor, xd, x.const_data_ptr(), od, o.const_data_ptr(), nullptr, nullptr,
        fd, f.const_data_ptr(), nullptr, nullptr, data_or_null(buffer), bytes, yd, out.mutable_data_ptr()));
    return {to_nchw(out)};
  }

  on_device(*grad, input);
  auto y = from_nchw(*grad);
  const CnnlDesc yd(y, CNNL_LAYOUT_NHWC);
  at::Tensor gx, go, gf;
  if (need_input || need_offset) {
    gx = at::empty(x.sizes(), x.options());
    go = at::empty(o.sizes(), o.options());
    UP_SDK(cnnlGetDCNBakcwardDataWorkspaceSize(
        handle, descriptor, xd, od, nullptr, fd, yd, xd, od, nullptr, &bytes));
    auto buffer = workspace(input, bytes);
    UP_SDK(cnnlDCNBackwardData(
        handle, descriptor, xd, x.const_data_ptr(), od, o.const_data_ptr(), nullptr, nullptr,
        fd, f.const_data_ptr(), yd, y.const_data_ptr(), data_or_null(buffer), bytes,
        xd, gx.mutable_data_ptr(), od, go.mutable_data_ptr(), nullptr, nullptr));
  }
  if (need_weight) {
    gf = at::empty(f.sizes(), f.options());
    UP_SDK(cnnlGetDCNBackwardWeightWorkspaceSize(
        handle, descriptor, xd, od, nullptr, yd, fd, nullptr, &bytes));
    auto buffer = workspace(input, bytes);
    UP_SDK(cnnlDCNBackwardWeight(
        handle, descriptor, xd, x.const_data_ptr(), od, o.const_data_ptr(), nullptr, nullptr,
        yd, y.const_data_ptr(), data_or_null(buffer), bytes, fd, gf.mutable_data_ptr(), nullptr, nullptr));
  }
  return {need_input ? to_nchw(gx) : at::Tensor(), need_offset ? to_nchw(go) : at::Tensor(),
          need_weight ? to_nchw(gf) : at::Tensor()};
}

}  // namespace

void launch_psroi(const void*, const void*, const void*, void*, float*, int*, int, int,
                   int64_t, int, int, int, float, int, bool, bool, cnrtQueue_t);

std::tuple<at::Tensor, at::Tensor> psroi(
    const at::Tensor& features, const at::Tensor& rois, int group, float scale,
    int channels, int ratio, bool align, const std::optional<at::Tensor>& grad,
    const std::optional<at::Tensor>& saved) {
  on_device(rois, features);
  const auto dtype = features.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf, "native PSRoI supports FP32 and FP16");
  TORCH_CHECK(group > 0 && channels > 0 && features.dim() == 4 &&
              features.size(1) == static_cast<int64_t>(channels) * group * group &&
              features.size(2) > 0 && features.size(3) > 0 &&
              rois.dim() == 2 && rois.size(1) == 5, "invalid native PSRoI dimensions");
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
                 grad ? values.const_data_ptr() : nullptr, grad ? nullptr : output.mutable_data_ptr(),
                 grad ? output.mutable_data_ptr<float>() : nullptr, mapping.mutable_data_ptr<int>(),
                 features.size(0), features.size(1), count, group, features.size(3), features.size(2),
                 scale, ratio, align, dtype == at::kHalf, queue);
    UP_SDK(cnrtGetLastError());
  }
  return {grad ? pack(output, dtype, queue) : output, mapping};
}

void bind_regions(module_& module) {
  module.def("roi_align", &roi_align);
  module.def("psroi", &psroi);
  module.def("deform_conv", &deform_conv);
}

}  // namespace up::mlu

