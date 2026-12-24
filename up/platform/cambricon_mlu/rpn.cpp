#include <cmath>
#include <algorithm>
#include <vector>
#include <ATen/ATen.h>
#include <pybind11/stl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <aten/mluop/mluopHandle.h>
#include <aten/mluop/mluopTensorDescriptors.h>

namespace {
// PAP uses continuous coordinates. Pair x and y to avoid four independent
// slice/scatter chains while keeping autograd on the regression deltas.
at::Tensor decoded_giou(const at::Tensor& boxes, const at::Tensor& deltas, const at::Tensor& target) {
    TORCH_CHECK(boxes.dim() == 2 && boxes.size(1) == 4);
    for (const auto* t : {&boxes, &deltas, &target}) {
        TORCH_CHECK(t->device() == boxes.device() && t->sizes() == boxes.sizes());
        TORCH_CHECK(t->scalar_type() == at::kFloat);
    }
    c10::DeviceGuard guard(boxes.device());
    const auto left = boxes.narrow(1, 0, 2);
    const auto size = boxes.narrow(1, 2, 2) - left;
    const auto center = deltas.narrow(1, 0, 2) * size + (left + size * 0.5);
    const auto log_size = deltas.narrow(1, 2, 2).clamp_max(std::log(1000.0 / 16.0));
    const auto half = log_size.exp() * size * 0.5;
    const auto lo = center - half, hi = center + half;
    const auto gt_lo = target.narrow(1, 0, 2), gt_hi = target.narrow(1, 2, 2);
    auto area = [](const at::Tensor& extent) {
        auto wh = extent.clamp_min(0);
        return wh.select(1, 0) * wh.select(1, 1);
    };
    const auto inter = area(at::minimum(hi, gt_hi) - at::maximum(lo, gt_lo));
    const auto united = (area(hi - lo) + area(gt_hi - gt_lo) - inter).clamp_min(1e-7);
    const auto cover = area(at::maximum(hi, gt_hi) - at::minimum(lo, gt_lo)).clamp_min(1e-7);
    return (inter / united - (cover - united) / cover + 1) / 2;
}

at::Tensor anchor_iou(const at::Tensor& anchors, const at::Tensor& gt) {
    // The SDK parallelizes along the second axis. Put the long axis there.
    const auto& a = gt;
    const auto& b = anchors;
    TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1 && a.device() == b.device());
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat);
    TORCH_CHECK(a.dim() == 2 && a.size(1) >= 4 && b.dim() == 2 && b.size(1) >= 4);
    TORCH_CHECK(a.numel() && b.numel());
    c10::DeviceGuard guard(a.device());
    auto x = a.narrow(1, 0, 4).contiguous();
    auto y = b.narrow(1, 0, 4).contiguous();
    auto result = at::empty({x.size(0), y.size(0)}, x.options());
    torch_mlu::MluOpTensorDescriptor xd, yd, rd;
    xd.set(x);
    yd.set(y);
    rd.set(result);
    auto status = mluOpBboxOverlaps(torch_mlu::getCurrentMluOpHandle(), 0, false, 1,
                                    xd.desc(), x.data_ptr(), yd.desc(), y.data_ptr(),
                                    rd.desc(), result.data_ptr());
    TORCH_CHECK(status == MLUOP_STATUS_SUCCESS, "MLU BboxOverlaps failed: ", status);
    return result.t();
}

// Match a batch without synchronizing the host for each image. Shared RPN
// anchors use the SDK's long axis. RoIs are image-specific.
// Overlap on MLU uses inclusive areas even when UP encodes continuous deltas.
at::Tensor roi_iou(const at::Tensor& boxes, const at::Tensor& gt) {
    auto lo = boxes.narrow(2, 0, 2), hi = boxes.narrow(2, 2, 2);
    auto gl = gt.narrow(2, 0, 2), gh = gt.narrow(2, 2, 2);
    auto left = at::maximum(lo.unsqueeze(1), gl.unsqueeze(2));
    auto right = at::minimum(hi.unsqueeze(1), gh.unsqueeze(2));
    auto inter = (right - left + 1).clamp_min_(0).prod(-1);
    auto area = (hi - lo + 1).prod(-1).unsqueeze(1);
    auto total = area + (gh - gl + 1).prod(-1).unsqueeze(2) - inter;
    return inter / total.clamp_min_(1);
}

at::Tensor batch_match(const at::Tensor& boxes, const at::Tensor& gt,
                       const at::Tensor& valid, double positive, double negative,
                       bool low_quality, double low_thresh) {
    TORCH_CHECK(boxes.dim() == 3 && boxes.size(2) == 4 && gt.dim() == 3);
    const auto batch = gt.size(0), count = gt.size(1);
    TORCH_CHECK(boxes.size(0) == batch || boxes.size(0) == 1);
    c10::DeviceGuard guard(boxes.device());
    auto iou = boxes.size(0) == 1
        ? anchor_iou(boxes[0], gt.flatten(0, 1)).t().view({batch, count, -1})
        : roi_iou(boxes, gt);
    iou.masked_fill_(~valid.unsqueeze(2), -1);
    auto best = iou.max(1);
    auto score = std::get<0>(best).clamp_min(0);
    auto pos = score > positive;
    auto neg = score < negative;
    if (low_quality) {
        auto near = iou >= at::amax(iou, {2}, true) - 1e-3;
        near.logical_and_(low_thresh > 0 ? iou > low_thresh : valid.unsqueeze(2));
        pos.logical_or_(near.any(1));
    }
    return at::where(pos, std::get<1>(best), at::where(neg, -1L, -2L));
}

// Batch the original UP dx, dy, log(w), log(h) target computations.
at::Tensor encode_targets(const at::Tensor& a, const at::Tensor& b, int offset) {
    TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1 && a.device() == b.device());
    TORCH_CHECK(a.dim() == 2 && a.size(1) == 4 && a.sizes() == b.sizes());
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat);
    TORCH_CHECK(offset == 0 || offset == 1);
    c10::DeviceGuard guard(a.device());
    auto xy = a.narrow(1, 0, 2);
    auto target_xy = b.narrow(1, 0, 2);
    auto wh = a.narrow(1, 2, 2) - xy + offset;
    auto target_wh = b.narrow(1, 2, 2) - target_xy + offset;
    auto delta = (target_xy + target_wh * 0.5) - (xy + wh * 0.5);
    return at::cat({delta / wh, (target_wh / wh).log()}, 1);
}

// Compact all FPN levels in one pass. Keep each image's exact input length
// and order for topk so equal scores keep the same proposals as UP.
at::Tensor merge_proposals(const at::Tensor& rois, int64_t batch, int64_t limit) {
    TORCH_CHECK(rois.dim() == 2 && rois.size(1) >= 6 && rois.scalar_type() == at::kFloat);
    TORCH_CHECK(batch > 0 && limit > 0 && batch * rois.size(0) <= 8 * 1024 * 1024);
    c10::DeviceGuard guard(rois.device());
    auto groups = at::arange(batch, rois.options()).unsqueeze(1) == rois.select(1, 0);
    auto counts = groups.sum(1).cpu().contiguous();
    auto ids = groups.nonzero().select(1, 1).contiguous();
    auto ordered = rois.index_select(0, ids);
    int64_t offset = 0;
    std::vector<at::Tensor> picked;
    picked.reserve(batch);
    for (int64_t i = 0; i < batch; ++i) {
        const int64_t size = counts.data_ptr<int64_t>()[i];
        if (!size)
            continue;
        auto block = ordered.narrow(0, offset, size);
        auto top = block.select(1, 5).topk(std::min(limit, size), 0, true, true);
        picked.push_back(block.index_select(0, std::get<1>(top)));
        offset += size;
    }
    if (picked.empty())
        return at::zeros({1, rois.size(1)}, rois.options());
    return at::cat(picked);
}

// XY-paired regression, channel-last box data and original per-level ordering.
template <int Offset>
at::Tensor proposals(const std::vector<at::Tensor>& anchors, const std::vector<at::Tensor>& deltas,
                     const std::vector<at::Tensor>& scores, const at::Tensor& bounds, int k) {
    TORCH_CHECK(bounds.device().type() == c10::DeviceType::PrivateUse1);
    TORCH_CHECK(bounds.dim() == 3 && bounds.size(1) == 1 && bounds.size(2) == 2);
    TORCH_CHECK(!anchors.empty() && anchors.size() == deltas.size() && deltas.size() == scores.size());
    c10::DeviceGuard guard(bounds.device());
    const int B = bounds.size(0), L = anchors.size();
    TORCH_CHECK(B > 0 && k > 0);
    for (int i = 0; i < L; ++i) {
        const auto count = anchors[i].size(0);
        TORCH_CHECK(anchors[i].sizes() == at::IntArrayRef({count, 4}));
        TORCH_CHECK(scores[i].sizes() == at::IntArrayRef({B, count, 1}));
        TORCH_CHECK(deltas[i].sizes() == at::IntArrayRef({B, count, 4}));
        for (const auto* x : {&scores[i], &anchors[i], &deltas[i]}) {
            TORCH_CHECK(x->scalar_type() == at::kFloat && x->device() == bounds.device());
        }
    }
    auto a = at::cat(anchors);
    auto xy = a.narrow(1, 0, 2);
    auto wh = a.narrow(1, 2, 2) - xy + Offset;
    auto ctr = xy + wh * 0.5;
    auto offset = at::cat(deltas, 1);
    auto center = offset.narrow(2, 0, 2) * wh + ctr;
    auto half = (offset.narrow(2, 2, 2).clamp_max(std::log(1000.0 / 16.0)).exp() * wh) * 0.5;
    auto lo = at::minimum((center - half).clamp_min_(0), bounds);
    auto hi = at::minimum((center + half - Offset).clamp_min_(0), bounds);
    auto valid = ((hi - lo + Offset) > 0).all(2);
    auto boxes = at::cat({lo, hi}, 2);
    auto out = at::zeros({L, B, k, 5}, a.options());
    const auto accepted = at::stack({at::isfinite(at::cat(scores, 1)).all(), valid.all()}).cpu();
    if (!accepted[0].item<bool>())
        return {};
    if (!accepted[1].item<bool>()) {
        if (Offset != 0)
            return {};
        // Preserve per-row topk tie order by compacting valid anchors before sorting.
        int pos = 0;
        for (int level = 0; level < L; ++level) {
            const int count = anchors[level].size(0);
            auto mask = valid.narrow(1, pos, count);
            auto counts = mask.sum(1).cpu();
            auto ids = at::nonzero(mask).select(1, 1).contiguous();
            auto x = boxes.narrow(1, pos, count);
            auto s = scores[level].squeeze(-1);
            int off = 0;
            for (int b = 0; b < B; ++b) {
                int size = counts[b].item<int>();
                if (size == 0)
                    continue;
                auto index = ids.narrow(0, off, size);
                auto values = s[b].index_select(0, index);
                int n = std::min(k, size);
                auto top = values.topk(n, 0, true, true);
                auto picked = index.index_select(0, std::get<1>(top));
                out[level][b].narrow(0, 0, n).copy_(
                    at::cat({x[b].index_select(0, picked), std::get<0>(top).unsqueeze(1)}, 1));
                off += size;
            }
            pos += count;
        }
        return out.view({L * B, k, 5});
    }
    int start = 0;
    for (int level = 0; level < L; ++level) {
        int count = anchors[level].size(0);
        int n = std::min(count, k);
        auto s = scores[level].squeeze(-1).contiguous();
        auto x = boxes.narrow(1, start, count);
        auto dst = out[level].narrow(1, 0, n);

        auto top = s.topk(n, 1, true, true);
        auto idx = std::get<1>(top).unsqueeze(-1).expand({B, n, 4});
        dst.copy_(at::cat({x.gather(1, idx), std::get<0>(top).unsqueeze(-1)}, 2));
        start += count;
    }
    return out.view({L * B, k, 5});
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("proposals", &proposals<1>);
    m.def("proposals_aligned", &proposals<0>);
    m.def("encode_targets", &encode_targets);
    m.def("batch_match", &batch_match);
    m.def("merge_proposals", &merge_proposals);
    m.def("decoded_giou", &decoded_giou);
    m.def("anchor_iou", &anchor_iou);
}
