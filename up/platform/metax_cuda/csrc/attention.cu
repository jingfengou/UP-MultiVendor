#include "attention.h"
#include <cmath>

namespace up_metax {
namespace {
// Each row belongs to one head of the same image. Load the key mask directly
// from [batch, keys] instead of broadcasting a float row for every head.
__global__ void pad_rows(const bool* mask, float* logits, int keys) {
    const int row = blockIdx.y * gridDim.x + blockIdx.x;
    const int offset = row * keys;
    const bool* src = mask + blockIdx.y * keys;
    for (int k = threadIdx.x; k < keys; k += blockDim.x)
        logits[offset + k] = src[k] ? -INFINITY : 0.0f;
}
}  // namespace

void expand_padding(const bool* mask, float* logits, int batch, int rows, int keys,
                    cudaStream_t stream) {
    pad_rows<<<dim3(rows, batch), 256, 0, stream>>>(mask, logits, keys);
}
}  // namespace up_metax
