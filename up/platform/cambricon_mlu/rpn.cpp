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
    m.def("anchor_iou", &anchor_iou);
}
