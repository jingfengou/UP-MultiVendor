// Sample the first k indices without advancing through the unused suffix.
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <mutex>
#include <numeric>
#include <vector>

at::Tensor randperm_prefix(int n, int k) {
    TORCH_CHECK(0 < k && k < n && n <= 2000000, "Unsupported permutation size");
    auto result = at::empty({k}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    auto* out = result.data_ptr<int64_t>();
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    // UP seeds the default CPU generator with the rank-specific seed.
    auto* rng = at::detail::getDefaultCPUGenerator().get<at::CPUGeneratorImpl>();
    std::lock_guard<std::mutex> lock(rng->mutex_);
    // Forward Fisher-Yates never revisits the prefix already returned.
    for (int i = 0; i < k; ++i) {
        const int j = i + rng->random() % (n - i);
        out[i] = perm[j];
        perm[j] = perm[i];
    }
    return result;
}

// Select offsets in nonzero([positive | negative]) in the same RNG order as
// sequential KeepBatchRoiSampler calls. Only the per-image counts cross to CPU.
at::Tensor batch_prefix(const at::Tensor& counts, int limit, int max_pos) {
    TORCH_CHECK(counts.device().is_cpu() && counts.is_contiguous() &&
                counts.dim() == 2 && counts.size(1) == 2);
    TORCH_CHECK(0 < max_pos && max_pos < limit);
    const auto* sizes = counts.data_ptr<int64_t>();
    auto order = at::empty({counts.size(0) * limit}, counts.options());
    auto* out = order.data_ptr<int64_t>();
    int64_t start = 0, written = 0;
    for (int64_t b = 0; b < counts.size(0); ++b) {
        int budget = max_pos;
        for (int group = 0; group < 2; ++group) {
            const auto n = sizes[2 * b + group];
            TORCH_CHECK(n >= 0 && n <= 2000000);
            const auto k = std::min<int64_t>(n, budget);
            if (k == n) {
                std::iota(out + written, out + written + k, start);
            } else {
                auto sample = randperm_prefix(n, k);
                const auto* indices = sample.data_ptr<int64_t>();
                for (int i = 0; i < k; ++i)
                    out[written + i] = start + indices[i];
            }
            budget = limit - k;
            start += n;
            written += k;
        }
    }
    return order.narrow(0, 0, written);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_prefix", &batch_prefix);
    m.def("randperm_prefix", &randperm_prefix);
}
