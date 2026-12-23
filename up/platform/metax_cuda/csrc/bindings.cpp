#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <unordered_set>
#include "activation.h"
#include "resnet.h"
#include "attention.h"
#include "ema.h"
#include "sgd.h"
#include "muon.h"
#include "image.h"
#include "assignment.h"
#include "matching.h"
#include <pybind11/stl.h>

namespace {
using at::Tensor;
using Optional = std::optional<Tensor>;

// Allocate the initial value of baddbmm directly in the output buffer.
Tensor attention_bias(const Tensor& mask, int64_t heads, int64_t queries) {
    TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == at::kBool && mask.dim() == 2 &&
                mask.is_contiguous(), "Expected a contiguous C500 padding mask");
    const auto batch = mask.size(0), keys = mask.size(1);
    constexpr auto limit = std::numeric_limits<int>::max();
    TORCH_CHECK(batch > 0 && batch <= 65535 && keys > 0 && keys <= 65535 &&
                heads > 0 && heads <= 128 && queries > 0 &&
                queries <= limit / batch / heads / keys, "Invalid attention dimensions");
    const c10::cuda::CUDAGuard guard(mask.device());
    auto out = at::empty({batch * heads, queries, keys}, mask.options().dtype(at::kFloat));
    up_metax::expand_padding(mask.data_ptr<bool>(), out.data_ptr<float>(), batch,
                             heads * queries, keys, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

up_metax::Shape layout(const Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 4,
                "Expected a C500 FP32 image tensor");
    TORCH_CHECK(x.numel() > 0 && x.numel() <= std::numeric_limits<int>::max(),
                "Invalid activation size");
    bool nhwc = !x.is_contiguous();
    TORCH_CHECK(x.size(0) <= 65535 && x.size(1) <= 65535, "Unsupported batch or channel count");
    TORCH_CHECK(!nhwc || x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "Expected contiguous NCHW or channels last");
    return {int(x.numel()), int(x.size(1)), int(x.size(2) * x.size(3)), nhwc};
}

const float* channel(const Tensor& x, const Tensor& v) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == at::kFloat &&
                v.is_contiguous() && v.numel() == x.size(1), "Expected one FP32 value per channel");
    return v.data_ptr<float>();
}

void check_like(const Tensor& x, const Tensor& y) {
    TORCH_CHECK(y.device() == x.device() && y.sizes() == x.sizes() &&
                y.scalar_type() == x.scalar_type() &&
                y.is_contiguous(x.is_contiguous() ? at::MemoryFormat::Contiguous :
                                                   at::MemoryFormat::ChannelsLast),
                "Mismatched activation device, shape, dtype or strides");
}

Tensor patches3x3(const Tensor& x, int64_t stride) {
    const auto dims = layout(x);
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                x.size(1) % 4 == 0 && x.storage_offset() % 4 == 0 &&
                (stride == 1 || stride == 2) && dims.size <= std::numeric_limits<int>::max() / 9,
                "Expected aligned NHWC FP32 input and stride one or two");
    const auto n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({n, (h-1)/stride+1, (w-1)/stride+1, 9*c}, x.options());
    up_metax::patches3x3(x.data_ptr<float>(), out.data_ptr<float>(), n, c, h, w, stride,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor residual_relu(const Tensor& path, const Tensor& shortcut) {
    const auto dims = layout(path);
    check_like(path, shortcut);
    TORCH_CHECK(dims.size % 4 == 0 && path.storage_offset() % 4 == 0 &&
                shortcut.storage_offset() % 4 == 0, "Expected aligned FP32 residual inputs");
    const c10::cuda::CUDAGuard guard(path.device());
    auto out = at::empty_like(path);
    up_metax::residual_relu(path.data_ptr<float>(), shortcut.data_ptr<float>(),
                            out.data_ptr<float>(), dims.size, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// For stride two, the even pixels only use the centre tap in each dimension.
// Run the native FP32 dX kernel on each non-empty parity class, then interleave.
Tensor stride2_dx(const Tensor& x, const Tensor& weight, const Tensor& dy) {
    constexpr auto nhwc = at::MemoryFormat::ChannelsLast;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto dims = layout(x);
    const auto n = x.size(0), c = x.size(1), h = x.size(2)/2, w = x.size(3)/2;
    TORCH_CHECK(dims.channels_last && c % 4 == 0 && x.size(2) == 2*h && x.size(3) == 2*w &&
                weight.dim() == 4 && weight.device() == x.device() &&
                weight.scalar_type() == at::kFloat && weight.size(1) == c &&
                weight.size(2) == weight.size(3) && (weight.size(2) == 1 || weight.size(2) == 3) &&
                dy.device() == x.device() && dy.scalar_type() == at::kFloat &&
                dy.sizes() == at::IntArrayRef({n, weight.size(0), h, w}),
                "Unexpected FP32 stride-two gradient layout");
    const bool projection = weight.size(2) == 1;
    const auto grad = dy.contiguous(nhwc);
    auto part = [&](int a, int b) {
        auto kernel = projection ? weight : weight.slice(2, 1-a, 3, 2)
                                               .slice(3, 1-b, 3, 2).contiguous(nhwc);
        // Only the input shape is needed for dX. Reuse storage, without copying x.
        const auto rows = h+a, cols = w+b;
        auto shape = x.as_strided({n, c, rows, cols}, {rows*cols*c, 1, cols*c, c});
        auto gradients = at::convolution_backward(grad, shape, kernel, std::nullopt,
            {1, 1}, {0, 0}, {1, 1}, false, {0, 0}, 1, {true, false, false});
        return std::get<0>(gradients).contiguous(nhwc);
    };
    auto even = part(0, 0);
    Tensor right, bottom, corner;
    if (!projection) {
        right = part(0, 1);
        bottom = part(1, 0);
        corner = part(1, 1);
    }
    auto out = at::empty_like(x);
    up_metax::merge_stride2(even.data_ptr<float>(), projection ? nullptr : right.data_ptr<float>(),
                            projection ? nullptr : bottom.data_ptr<float>(),
                            projection ? nullptr : corner.data_ptr<float>(), out.data_ptr<float>(),
                            n, c, h, w, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor matching_cost(const Tensor& prob, const Tensor& boxes, const Tensor& labels,
                     const Tensor& targets, const Tensor& l1, const std::vector<int64_t>& sizes,
                     float bbox, float category, float giou) {
    TORCH_CHECK(prob.is_cuda() && prob.dim() == 4 && labels.dim() == 1,
                "Expected [layers, batch, queries, classes] probabilities and 1-D labels");
    for (const Tensor* x : {&prob, &boxes, &targets, &labels, &l1}) {
        TORCH_CHECK(x->device() == prob.device() && x->is_contiguous() &&
                    x->scalar_type() == (x == &labels ? at::kLong : at::kFloat) &&
                    x->numel() <= std::numeric_limits<int>::max(),
                    "Matching requires contiguous FP32 and int64 inputs on one C500");
    }
    up_metax::Matching d{};
    int64_t n = labels.numel(), b = prob.size(1);
    TORCH_CHECK(prob.numel() > 0 && b <= d.capacity && prob.size(0) <= 65535 &&
                n + b <= 65535 && sizes.size() == size_t(b) &&
                prob.size(0) * (n + b) * prob.size(2) <= std::numeric_limits<int>::max(),
                "Unsupported matching dimensions");
    d.layers = prob.size(0);
    d.batch = b;
    d.queries = prob.size(2);
    d.classes = prob.size(3);
    d.targets = n;
    d.bbox = bbox;
    d.category = category;
    d.giou = giou;
    TORCH_CHECK(boxes.sizes() == at::IntArrayRef({d.layers, b, d.queries, 4}) &&
                targets.sizes() == at::IntArrayRef({n, 4}) &&
                l1.sizes() == at::IntArrayRef({d.layers, b * d.queries, n}),
                "Invalid matching boxes or L1 distances");
    int running = 0;
    for (int i = 0; i < d.batch; ++i) {
        TORCH_CHECK(sizes[i] >= 0 && sizes[i] <= n, "Invalid number of targets");
        running += sizes[i];
        TORCH_CHECK(running <= n, "Too many targets");
        d.end[i] = running;
    }
    TORCH_CHECK(running == n, "Missing targets");
    const c10::cuda::CUDAGuard guard(prob.device());
    Tensor out = at::empty({d.layers, n + b, d.queries}, prob.options());
    up_metax::matching_cost(d, prob.data_ptr<float>(), boxes.data_ptr<float>(),
                            labels.data_ptr<int64_t>(), targets.data_ptr<float>(),
                            l1.data_ptr<float>(), out.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor stem_pool(const Tensor& x, const Tensor& scale, const Tensor& bias) {
    auto s = layout(x);
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast) && s.channels == 64 &&
                x.size(2) <= 131070, "Expected a 64-channel NHWC stem");
    const c10::cuda::CUDAGuard guard(x.device());
    auto src = x.data_ptr<float>();
    auto a = channel(x, scale);
    auto b = channel(x, bias);
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(a) |
                 reinterpret_cast<uintptr_t>(b)) % 16) == 0, "Unaligned stem input");
    auto out = at::empty({x.size(0), 64, (x.size(2) + 1) / 2, (x.size(3) + 1) / 2},
                         x.options().memory_format(at::MemoryFormat::ChannelsLast));
    up_metax::stem_pool(src, a, b, out.data_ptr<float>(), x.size(0), x.size(2), x.size(3),
                        at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor normalize_u8(const Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kByte && x.is_non_overlapping_and_dense() &&
                x.numel() > 0 && x.numel() <= std::numeric_limits<int>::max() &&
                x.numel() % 4 == 0 && x.storage_offset() % 4 == 0,
                "Expected a dense vector-aligned uint8 image");
    const c10::cuda::CUDAGuard guard(x.device());
    Tensor out = at::empty_like(x, x.options().dtype(at::kFloat), at::MemoryFormat::Preserve);
    up_metax::normalize_u8(x.numel(), x.data_ptr<uint8_t>(), out.data_ptr<float>(),
                           at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<Tensor, Tensor> detr_batch(const Tensor& data, const Tensor& lut,
                                     const std::vector<std::pair<int, int>>& sizes) {
    TORCH_CHECK(data.is_cuda() && data.scalar_type() == at::kByte && data.dim() == 1 &&
                data.is_contiguous() && !sizes.empty(), "Expected packed RGB bytes");
    TORCH_CHECK(lut.device() == data.device() && lut.scalar_type() == at::kFloat &&
                lut.is_contiguous() && lut.dim() == 2 && lut.size(0) == 3 &&
                lut.size(1) == 256 && !lut.requires_grad(), "Expected a fixed 3 x 256 RGB lookup");
    int height = 0, width = 0;
    int64_t bytes = 0;
    for (auto [h, w] : sizes) {
        TORCH_CHECK(h > 0 && w > 0, "Invalid image dimensions");
        height = std::max(height, h);
        width = std::max(width, w);
        TORCH_CHECK(int64_t(height) * width <= std::numeric_limits<int>::max() / 3,
                    "Padded image is too large");
        bytes += int64_t(h) * w * 3;
    }
    TORCH_CHECK(bytes == data.numel(), "Image sizes do not match RGB bytes");
    const c10::cuda::CUDAGuard guard(data.device());
    int64_t count = sizes.size();
    auto out = at::empty({count, 3, height, width}, data.options().dtype(at::kFloat));
    auto mask = at::empty({count, height, width}, data.options().dtype(at::kBool));
    auto stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* src = data.data_ptr<uint8_t>();
    float* dst = out.data_ptr<float>();
    bool* pad = mask.data_ptr<bool>();
    for (auto [h, w] : sizes) {
        up_metax::detr_image(h, w, height, width, src, lut.data_ptr<float>(), dst, pad, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        src += 3 * h * w;
        dst += 3 * height * width;
        pad += height * width;
    }
    return {out, mask};
}

Tensor restore_boxes(const Tensor& decoded, const std::vector<std::array<double, 5>>& shapes) {
    TORCH_CHECK(decoded.is_cuda() && decoded.scalar_type() == at::kFloat && decoded.dim() == 3 &&
                decoded.size(2) == 6 && decoded.size(0) == int64_t(shapes.size()) &&
                decoded.is_contiguous() && !decoded.requires_grad() && decoded.numel() > 0 &&
                decoded.numel() <= std::numeric_limits<int>::max() &&
                shapes.size() <= up_metax::BoxBatch::kCapacity, "Expected FP32 YOLO detections");
    up_metax::BoxBatch transforms{};
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto [x, y, gain, width, height] = shapes[i];
        TORCH_CHECK(gain > 0 && width > 0 && height > 0, "Invalid scaling geometry");
        transforms.images[i] = {float(x), float(y), float(1. / gain), float(width), float(height)};
    }
    const c10::cuda::CUDAGuard guard(decoded.device());
    auto out = at::empty_like(decoded);
    up_metax::restore_boxes(decoded.data_ptr<float>(), out.data_ptr<float>(), decoded.size(0),
                            decoded.size(1), transforms, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor upsample_cat(const Tensor& x, const Tensor& skip) {
    TORCH_CHECK(x.is_cuda() && x.device() == skip.device() && x.dim() == 4 && skip.dim() == 4 &&
                x.scalar_type() == skip.scalar_type() && x.size(0) == skip.size(0) &&
                (x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat) &&
                x.numel() > 0 && skip.numel() > 0 && skip.numel() < std::numeric_limits<int>::max() &&
                x.numel() <= (std::numeric_limits<int>::max() - skip.numel()) / 4 &&
                x.size(2) * 2 == skip.size(2) && x.size(3) * 2 == skip.size(3),
                "Expected two feature maps with a 2:1 spatial ratio");
    int pack = 16 / x.element_size();
    for (const auto& t : {x, skip})
        TORCH_CHECK(t.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                    t.size(1) % pack == 0 && t.storage_offset() % pack == 0,
                    "Expected aligned channels-last features");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({skip.size(0), x.size(1) + skip.size(1), skip.size(2), skip.size(3)},
                         x.options().memory_format(at::MemoryFormat::ChannelsLast));
    up_metax::upsample_cat(skip.numel() / skip.size(1), skip.size(3), x.size(1) / pack,
                          skip.size(1) / pack, x.data_ptr(), skip.data_ptr(), out.data_ptr(),
                          at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor bias_silu(const Tensor& x, const Tensor& bias) {
    auto dims = layout(x);
    const c10::cuda::CUDAGuard guard(x.device());
    Tensor out = at::empty_like(x);
    up_metax::bias_silu(dims, x.data_ptr<float>(), channel(x, bias),
                        out.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor affine_relu(const Tensor& x, const Tensor& scale, const Tensor& bias,
                   const Optional& skip, const Optional& skip_scale, const Optional& skip_bias) {
    auto dims = layout(x);
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(bool(skip_scale) == bool(skip_bias) && (!skip_scale || skip),
                "Incomplete projection");
    if (skip) check_like(x, *skip);
    Tensor out = at::empty_like(x);
    up_metax::affine_relu(dims, x.data_ptr<float>(), channel(x, scale), channel(x, bias),
                          skip ? skip->data_ptr<float>() : nullptr,
                          skip_scale ? channel(x, *skip_scale) : nullptr,
                          skip_bias ? channel(x, *skip_bias) : nullptr,
                          out.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<Tensor, Optional> affine_relu_backward(const Tensor& dy, const Tensor& y,
        const Tensor& scale, bool residual, const Optional& skip_scale) {
    auto dims = layout(y);
    const c10::cuda::CUDAGuard guard(y.device());
    check_like(y, dy);
    TORCH_CHECK(!skip_scale || residual, "Expected residual for projection");
    Tensor dx = at::empty_like(y);
    Optional ds;
    if (residual) ds = at::empty_like(y);
    up_metax::affine_relu_backward(dims, dy.data_ptr<float>(), y.data_ptr<float>(),
            channel(y, scale), skip_scale ? channel(y, *skip_scale) : nullptr,
            dx.data_ptr<float>(), ds ? ds->data_ptr<float>() : nullptr,
            at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dx, ds);
}

up_metax::Assignment dimensions(int64_t batch, int64_t targets, int64_t anchors, int k) {
    TORCH_CHECK(batch > 0 && targets > 0 && anchors >= k && k >= 1 &&
                batch <= 65535 && targets <= 65535 && batch * targets <= 65535 &&
                anchors <= std::numeric_limits<int>::max() / (batch * targets) &&
                anchors <= std::numeric_limits<int>::max() / 2,
                "Invalid task-aligned assignment shape");
    return {int(batch), int(targets), int(anchors), k};
}

Tensor inside(const Tensor& anchors, const Tensor& boxes, const Tensor& valid, double eps) {
    TORCH_CHECK(anchors.is_cuda() && boxes.device() == anchors.device() &&
                valid.device() == anchors.device() && anchors.scalar_type() == at::kFloat &&
                boxes.scalar_type() == at::kFloat && valid.scalar_type() == at::kBool &&
                anchors.is_contiguous() && boxes.is_contiguous() && valid.is_contiguous() &&
                anchors.dim() == 2 && anchors.size(1) == 2 && boxes.dim() == 3 &&
                boxes.size(2) == 4 && valid.numel() == boxes.numel() / 4, "Invalid box inputs");
    auto d = dimensions(boxes.size(0), boxes.size(1), anchors.size(0), 1);
    const c10::cuda::CUDAGuard guard(boxes.device());
    Tensor mask = at::empty({d.batch, d.targets, d.anchors}, valid.options());
    up_metax::inside(d, anchors.data_ptr<float>(), boxes.data_ptr<float>(), valid.data_ptr<bool>(),
                     float(eps), mask.data_ptr<bool>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return mask;
}

std::tuple<Tensor, Tensor> metrics(const Tensor& mask, const Tensor& targets,
                                   const Tensor& boxes, const Tensor& labels,
                                   const Tensor& scores) {
    TORCH_CHECK(mask.is_cuda() && mask.dim() == 3 && mask.scalar_type() == at::kBool &&
                mask.is_contiguous(), "Expected a contiguous target mask");
    auto d = dimensions(mask.size(0), mask.size(1), mask.size(2), 1);
    for (const auto& t : {targets, boxes, labels, scores})
        TORCH_CHECK(t.device() == mask.device() && t.is_contiguous(), "Invalid metric input");
    TORCH_CHECK(targets.scalar_type() == at::kFloat && targets.dim() == 3 &&
                targets.size(0) == d.batch && targets.size(1) == d.targets && targets.size(2) == 4 &&
                boxes.scalar_type() == at::kFloat && boxes.dim() == 3 &&
                boxes.size(0) == d.batch && boxes.size(1) == d.anchors && boxes.size(2) == 4 &&
                labels.scalar_type() == at::kLong && labels.dim() == 2 &&
                labels.size(0) == d.batch && labels.size(1) == d.targets &&
                (scores.scalar_type() == at::kFloat || scores.scalar_type() == at::kHalf) &&
                scores.dim() == 3 && scores.size(0) == d.batch && scores.size(1) == d.anchors &&
                scores.size(2) > 0 && scores.size(2) <= std::numeric_limits<int>::max(),
                "Invalid target matching inputs");
    const c10::cuda::CUDAGuard guard(mask.device());
    Tensor overlaps = at::empty(mask.sizes(), boxes.options());
    Tensor alignment = at::empty_like(overlaps);
    up_metax::metrics(d, mask.data_ptr<bool>(), targets.data_ptr<float>(), boxes.data_ptr<float>(),
                      labels.data_ptr<int64_t>(), scores.data_ptr(), scores.size(2),
                      scores.scalar_type() == at::kHalf, overlaps.data_ptr<float>(),
                      alignment.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {overlaps, alignment};
}

std::tuple<Tensor, Tensor, Tensor> assign(const Tensor& mask, const Tensor& overlaps,
                                         const Tensor& alignment, int k, int final_k, double eps) {
    TORCH_CHECK(mask.is_cuda() && mask.dim() == 3 && mask.scalar_type() == at::kBool &&
                mask.is_contiguous() && mask.sizes() == overlaps.sizes() &&
                mask.device() == overlaps.device() && overlaps.scalar_type() == at::kFloat &&
                overlaps.is_contiguous() && (final_k == k || final_k == 1),
                "Invalid task-aligned assignment inputs");
    check_like(overlaps, alignment);
    auto d = dimensions(mask.size(0), mask.size(1), mask.size(2), k);
    const c10::cuda::CUDAGuard guard(mask.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto opts = alignment.options();
    Tensor winners = at::full({d.batch, d.anchors}, -1, opts.dtype(at::kInt));
    // Keep the original topk implementation, including the tie order when
    // all scores for a row are zero.
    Tensor best = std::get<1>(at::topk(alignment, k, -1)).contiguous();
    Tensor selected, last;
    if (k != final_k) selected = at::zeros_like(alignment);
    up_metax::choose(d, mask.data_ptr<bool>(), overlaps.data_ptr<float>(), alignment.data_ptr<float>(),
                     best.data_ptr<int64_t>(), winners.data_ptr<int>(),
                     selected.defined() ? selected.data_ptr<float>() : nullptr, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (selected.defined()) last = std::get<1>(at::topk(selected, 1, -1)).contiguous();
    Tensor stats = at::zeros({d.batch, d.targets, 2}, opts);
    Tensor index = at::empty(winners.sizes(), opts.dtype(at::kLong));
    Tensor foreground = at::empty(winners.sizes(), mask.options());
    Tensor weight = at::empty({d.batch, d.anchors, 1}, opts);
    up_metax::normalize(d, overlaps.data_ptr<float>(), alignment.data_ptr<float>(),
                        last.defined() ? last.data_ptr<int64_t>() : nullptr, stats.data_ptr<float>(),
                        float(eps), winners.data_ptr<int>(), index.data_ptr<int64_t>(),
                        foreground.data_ptr<bool>(), weight.data_ptr<float>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(index, foreground, weight);
}

// Writes the two native lerps directly into the momentum buffer and the
// graph's stable FP32 input. Validate the entire list before any write.
bool try_muon_input(const std::vector<Tensor>& inputs, const std::vector<Tensor>& grads,
                    const std::vector<Tensor>& buffers, double momentum) {
    const auto n = inputs.size();
    if (!n || n != grads.size() || n != buffers.size() ||
        !(momentum >= 0. && momentum < 1.) || c10::GradMode::is_enabled()) return false;
    const auto device = inputs.front().device();
    if (!device.is_cuda()) return false;
    std::unordered_set<const void*> writes;
    auto supported = [&](const Tensor& t) {
        return t.device() == device && t.scalar_type() == at::kFloat &&
               (t.is_contiguous() ||
                (t.dim() == 4 && t.is_contiguous(at::MemoryFormat::ChannelsLast))) &&
               !t.requires_grad() && !t.is_neg() &&
               !t.is_inference() && !t.is_conj();
    };
    for (size_t i = 0; i < n; ++i) {
        const auto& x = inputs[i];
        const auto& g = grads[i];
        const auto& b = buffers[i];
        if (!supported(x) || !supported(g) || !supported(b) || x.dim() != 2 ||
            (g.dim() != 4 && g.dim() != 2) || x.size(0) != g.size(0) ||
            !x.numel() || x.numel() != g.numel() || g.sizes() != b.sizes() ||
            x.numel() > std::numeric_limits<int>::max() ||
            !writes.insert(x.storage().unsafeGetStorageImpl()).second ||
            !writes.insert(b.storage().unsafeGetStorageImpl()).second) return false;
    }
    for (const auto& g : grads)
        if (writes.count(g.storage().unsafeGetStorageImpl())) return false;
    const c10::cuda::CUDAGuard guard(device);
    up_metax::SgdList list{};
    for (size_t i = 0; i < n; ++i) {
        int k = list.count++;
        auto& t = list.tensors[k];
        t.param = inputs[i].data_ptr<float>();
        t.cols = inputs[i].size(1);
        t.spatial = grads[i].dim() == 4 ? grads[i].size(2) * grads[i].size(3) : 1;
        t.channels = t.cols / t.spatial;
        t.grad_last = !grads[i].is_contiguous();
        t.param_last = !buffers[i].is_contiguous();
        t.grad = grads[i].data_ptr<float>();
        t.momentum = buffers[i].data_ptr<float>();
        t.length = inputs[i].numel();
        list.starts[k + 1] = list.starts[k] + (t.length - 1) / list.tile + 1;
        inputs[i].unsafeGetTensorImpl()->bump_version();
        buffers[i].unsafeGetTensorImpl()->bump_version();
        if (list.count == list.capacity || i + 1 == n) {
            up_metax::muon_input(list, float(1. - momentum), float(momentum),
                                 at::cuda::getCurrentCUDAStream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            list.count = 0;
        }
    }
    return true;
}

bool try_sgd(const std::vector<Tensor>& params, const std::vector<Tensor>& grads,
             const std::vector<Tensor>& buffers, const std::vector<Tensor>& directions,
             const std::vector<double>& lrs, double muon, double sgd, double momentum,
             double decay) {
    const auto n = params.size();
    TORCH_CHECK(n == grads.size() && n == buffers.size() && n == lrs.size() &&
                (directions.empty() || n == directions.size()), "Mismatched SGD tensor lists");
    if (!n) return true;
    const auto device = params.front().device();
    if (!device.is_cuda()) return false;
    std::unordered_set<const void*> writes;
    auto supported = [&](const Tensor& t) {
        return t.device() == device && t.scalar_type() == at::kFloat &&
               (t.is_contiguous() || (t.dim() == 4 && t.is_contiguous(at::MemoryFormat::ChannelsLast)));
    };
    for (size_t i = 0; i < n; ++i) {
        const auto& p = params[i];
        const auto& g = grads[i];
        const auto& b = buffers[i];
        if (!supported(p) || !supported(g) || !supported(b) || p.numel() == 0 ||
            p.numel() > std::numeric_limits<int>::max() || p.dim() == 0 ||
            g.sizes() != p.sizes() || b.sizes() != p.sizes() || b.strides() != p.strides() ||
            !writes.insert(p.storage().unsafeGetStorageImpl()).second ||
            !writes.insert(b.storage().unsafeGetStorageImpl()).second)
            return false;
        if (!directions.empty()) {
            const auto& m = directions[i];
            // Only square convolution kernels use the unit scaling handled here.
            if (p.dim() != 4 || p.size(2) != p.size(3) || m.device() != device ||
                m.scalar_type() != at::kBFloat16 || m.dim() != 2 || m.size(0) != p.size(0) ||
                m.numel() != p.numel() || (!m.is_contiguous() && !m.t().is_contiguous()))
                return false;
        }
    }
    const c10::cuda::CUDAGuard guard(device);
    for (const auto& t : grads)
        if (writes.count(t.storage().unsafeGetStorageImpl())) return false;
    up_metax::SgdList list{};
    for (size_t i = 0; i < n; ++i) {
        const auto& p = params[i];
        int k = list.count++;
        auto& t = list.tensors[k];
        t.param = p.data_ptr<float>();
        t.grad = grads[i].data_ptr<float>();
        t.momentum = buffers[i].data_ptr<float>();
        t.length = p.numel();
        t.rows = p.size(0);
        t.cols = t.length / t.rows;
        t.spatial = p.dim() == 4 ? p.size(2) * p.size(3) : 1;
        t.channels = t.cols / t.spatial;
        t.param_last = !p.is_contiguous();
        t.grad_last = !grads[i].is_contiguous();
        t.sgd_lr = float(lrs[i] * (directions.empty() ? 1. : sgd));
        if (!directions.empty()) {
            const auto& m = directions[i];
            t.direction = reinterpret_cast<const uint16_t*>(m.data_ptr<at::BFloat16>());
            t.transposed = !m.is_contiguous();
            t.muon_lr = float(lrs[i] * muon);
        }
        list.starts[k + 1] = list.starts[k] + (t.length - 1) / list.tile + 1;
        p.unsafeGetTensorImpl()->bump_version();
        buffers[i].unsafeGetTensorImpl()->bump_version();
        if (list.count == list.capacity || i + 1 == n) {
            up_metax::sgd(list, float(momentum), float(decay), at::cuda::getCurrentCUDAStream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            list.count = 0;
        }
    }
    return true;
}

bool try_ema(const std::vector<Tensor>& dst, const std::vector<Tensor>& src, double decay) {
    TORCH_CHECK(dst.size() == src.size(), "Mismatched EMA tensor lists");
    if (dst.empty()) return true;
    const auto device = dst.front().device();
    if (!device.is_cuda()) return false;
    std::unordered_set<const void*> writes;
    // Validate the entire list before writing. A fallback must never update a
    // prefix of the moving averages twice.
    for (size_t i = 0; i < dst.size(); ++i) {
        const auto& x = dst[i];
        const auto& y = src[i];
        if (x.device() != device || y.device() != device || x.scalar_type() != at::kFloat ||
            y.scalar_type() != at::kFloat || x.sizes() != y.sizes() || x.strides() != y.strides() ||
            !x.is_non_overlapping_and_dense() || x.numel() > std::numeric_limits<int>::max() ||
            x.requires_grad() || !writes.insert(x.storage().unsafeGetStorageImpl()).second)
            return false;
    }

    const c10::cuda::CUDAGuard guard(device);
    for (const auto& t : src)
        if (writes.count(t.storage().unsafeGetStorageImpl())) return false;
    up_metax::EmaList list{};
    auto flush = [&]() {
        up_metax::ema(list, decay, at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        list.count = 0;
    };
    for (size_t i = 0; i < dst.size(); ++i) {
        int size = dst[i].numel();
        if (!size) continue;
        int k = list.count++;
        list.dst[k] = dst[i].data_ptr<float>();
        list.src[k] = src[i].data_ptr<float>();
        list.length[k] = size;
        list.starts[k + 1] = list.starts[k] + (size - 1) / list.tile + 1;
        dst[i].unsafeGetTensorImpl()->bump_version();
        if (list.count == list.capacity) flush();
    }
    if (list.count) flush();
    return true;
}

// The current iterate may be transposed. All right operands are dense
// products from mm and must not share storage with any destination.
void muon_poly(const std::vector<Tensor>& dst, const std::vector<Tensor>& src,
               double factor, bool add) {
    TORCH_CHECK(dst.size() == src.size() && !dst.empty(), "Invalid Muon matrix lists");
    auto device = dst.front().device();
    TORCH_CHECK(device.is_cuda(), "Expected C500 Muon matrices");
    std::unordered_set<const void*> writes;
    for (size_t i = 0; i < dst.size(); ++i) {
        const auto& d = dst[i];
        const auto& s = src[i];
        TORCH_CHECK(d.device() == device && s.device() == device &&
                    d.scalar_type() == at::kBFloat16 && s.scalar_type() == at::kBFloat16 &&
                    !d.requires_grad() && !s.requires_grad() && d.dim() == 2 &&
                    d.sizes() == s.sizes() && d.numel() > 0 &&
                    d.numel() <= std::numeric_limits<int>::max() && s.is_contiguous() &&
                    (d.is_contiguous() || d.t().is_contiguous()) &&
                    writes.insert(d.storage().unsafeGetStorageImpl()).second,
                    "Invalid Muon matrix layout, dtype or destination");
    }
    for (const auto& s : src)
        TORCH_CHECK(!writes.count(s.storage().unsafeGetStorageImpl()), "Aliased Muon buffers");
    const c10::cuda::CUDAGuard guard(device);
    up_metax::MuonList list{};
    for (size_t i = 0; i < dst.size(); ++i) {
        int k = list.count++;
        const auto& d = dst[i];
        auto& t = list.entries[k];
        t.dst = static_cast<uint16_t*>(d.data_ptr());
        t.src = static_cast<const uint16_t*>(src[i].data_ptr());
        t.length = d.numel();
        t.rows = d.size(0);
        t.columns = d.is_contiguous() ? 0 : d.size(1);
        list.starts[k + 1] = list.starts[k] + (t.length - 1) / list.tile + 1;
        d.unsafeGetTensorImpl()->bump_version();
        if (list.count == list.capacity || i + 1 == dst.size()) {
            up_metax::muon_poly(list, float(factor), add, at::cuda::getCurrentCUDAStream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            list.count = 0;
        }
    }
}
}  // namespace

void register_coco_output(pybind11::module_& m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    register_coco_output(m);
    m.def("attention_bias", &attention_bias);
    m.def("matching_cost", &matching_cost);
    m.def("inside", &inside);
    m.def("metrics", &metrics);
    m.def("assign", &assign);
    m.def("try_muon_input", &try_muon_input);
    m.def("try_sgd", &try_sgd);
    m.def("muon_poly_", &muon_poly);
    m.def("try_ema", &try_ema);
    m.def("normalize_u8", &normalize_u8);
    m.def("detr_batch", &detr_batch);
    m.def("restore_boxes", &restore_boxes);
    m.def("upsample_cat", &upsample_cat);
    m.def("stem_pool", &stem_pool);
    m.def("bias_silu", &bias_silu);
    m.def("affine_relu", &affine_relu);
    m.def("affine_relu_backward", &affine_relu_backward);
    m.def("residual_relu", &residual_relu);
    m.def("patches3x3", &patches3x3);
    m.def("stride2_dx", &stride2_dx);
}
