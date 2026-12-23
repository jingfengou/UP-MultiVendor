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
#include "assignment.h"
#include <pybind11/stl.h>

namespace {
using at::Tensor;
using Optional = std::optional<Tensor>;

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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("inside", &inside);
    m.def("metrics", &metrics);
    m.def("assign", &assign);
}
