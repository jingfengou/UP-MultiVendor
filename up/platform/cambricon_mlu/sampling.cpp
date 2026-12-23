// Sample the first k indices without advancing through the unused suffix.
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("randperm_prefix", &randperm_prefix);
}
