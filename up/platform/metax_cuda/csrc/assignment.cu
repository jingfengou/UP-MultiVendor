#include "assignment.h"
#include <cuda_fp16.h>
#include <c10/macros/Macros.h>

namespace up_metax {
namespace {
constexpr int threads = 256;

int blocks(int n) { return (n - 1) / threads + 1; }

__global__ void test_bounds(Assignment d, const float* anchors, const float* boxes,
                            const bool* valid, float eps, bool* mask) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= d.anchors) return;
    int row = blockIdx.y;
    float x = anchors[2 * a], y = anchors[2 * a + 1];
    const float* box = boxes + 4 * row;
    mask[row * d.anchors + a] = valid[row] && x - box[0] > eps && box[2] - x > eps &&
                                y - box[1] > eps && box[3] - y > eps;
}

// Match complete_iou(target, prediction). This path is used only for detached
// assignment. The differentiable box regression loss stays in PyTorch.
__device__ float square(float x) { return x * x; }

__device__ float overlap(const float* a, const float* b) {
    constexpr float eps = 1.e-7f;
    float w = a[2] - a[0], h = a[3] - a[1] + eps;
    float u = b[2] - b[0], v = b[3] - b[1] + eps;
    float dx = fminf(a[2], b[2]) - fmaxf(a[0], b[0]);
    float dy = fminf(a[3], b[3]) - fmaxf(a[1], b[1]);
    float area = fmaxf(dx, 0.f) * fmaxf(dy, 0.f);
    float iou = area / (w * h + u * v - area + eps);
    float diag = square(fmaxf(a[2], b[2]) - fminf(a[0], b[0])) +
                 square(fmaxf(a[3], b[3]) - fminf(a[1], b[1])) + eps;
    float dist = (square(b[0] + b[2] - a[0] - a[2]) +
                  square(b[1] + b[3] - a[1] - a[3])) * .25f;
    constexpr float four_over_pi_squared = 0.4052847345693511f;
    float aspect = four_over_pi_squared * square(atanf(u / v) - atanf(w / h));
    float weight = aspect / (aspect - iou + (1.f + eps));
    float ciou = iou - (dist / diag + aspect * weight);
    return ciou < 0.f ? 0.f : ciou;
}

__device__ float confidence(float s) { return s; }
__device__ float confidence(__half s) { return __half2float(s); }

template <typename T>
__global__ void pair_metrics(Assignment d, const bool* mask, const float* targets,
                             const float* boxes, const int64_t* labels,
                             const T* scores, int classes, float* overlaps, float* alignment) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= d.anchors) return;
    int row = blockIdx.y;
    int offset = row * d.anchors + a;
    float iou = 0.f, metric = 0.f;
    if (mask[offset]) {
        int64_t label = labels[row];
        CUDA_KERNEL_ASSERT(label >= 0 && label < classes);
        int64_t i = (row / d.targets) * d.anchors + a;
        iou = overlap(targets + 4 * row, boxes + 4 * i);
        float s = confidence(scores[i * classes + label]);
        // Use powf, not a product of squares. The latter can change top-k.
        metric = sqrtf(s) * powf(iou, 6.f);
    }
    overlaps[offset] = iou;
    alignment[offset] = metric;
}

__global__ void mark(Assignment d, const bool* mask, const int64_t* best, int* winners) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.batch * d.targets * d.topk) return;
    int row = i / d.topk;
    int a = best[i];
    if (mask[row * d.anchors + a]) {
        int* slot = winners + (row / d.targets) * d.anchors + a;
        if (atomicCAS(slot, -1, row) != -1) atomicExch(slot, -2);
    }
}

// Conflicts use the first maximum over *all* targets, even when the winning
// target did not nominate this anchor. This is the reference argmax rule.
__global__ void resolve(Assignment d, const float* overlaps, const float* alignment,
                        int* winners, float* selected) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.batch * d.anchors || winners[i] == -1) return;
    int a = i % d.anchors;
    int row = winners[i];
    if (row == -2) {
        int start = (i / d.anchors) * d.targets;
        row = start;
        float max_iou = overlaps[row * d.anchors + a];
        for (int r = start + 1; r < start + d.targets; ++r) {
            float val = overlaps[r * d.anchors + a];
            if (val > max_iou || (isnan(val) && !isnan(max_iou))) {
                max_iou = val;
                row = r;
            }
        }
        winners[i] = row;
    }
    if (selected) selected[row * d.anchors + a] = alignment[row * d.anchors + a];
}

__global__ void reduce_max(Assignment d, const float* overlaps, const float* alignment,
                           const int64_t* last, int* winners, float* stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.batch * d.anchors) return;
    int row = winners[i];
    if (row < 0) return;
    int a = i % d.anchors;
    if (last && last[row] != a) {
        winners[i] = -1;
        return;
    }
    // CIoU is clamped to zero, and both metrics are nonnegative. Unsigned
    // IEEE bit order permits an exact, order-independent max reduction.
    int k = row * d.anchors + a;
    auto* bits = reinterpret_cast<unsigned int*>(stats) + 2 * row;
    atomicMax(bits, __float_as_uint(fabsf(alignment[k])));
    atomicMax(bits + 1, __float_as_uint(fabsf(overlaps[k])));
}

__global__ void finish(Assignment d, const float* alignment, const int* winners,
                       const float* stats, float eps, int64_t* index, bool* foreground,
                       float* weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.batch * d.anchors) return;
    int row = winners[i];
    foreground[i] = row >= 0;
    // Reference argmax selects target 0 for background anchors.
    index[i] = row < 0 ? (i / d.anchors) * d.targets : row;
    weight[i] = row < 0 ? 0.f : alignment[row * d.anchors + i % d.anchors] *
                                  stats[2 * row + 1] / (stats[2 * row] + eps);
}

}  // namespace

void inside(Assignment d, const float* anchors, const float* boxes, const bool* valid,
            float eps, bool* mask, cudaStream_t stream) {
    dim3 grid(blocks(d.anchors), d.batch * d.targets);
    test_bounds<<<grid, threads, 0, stream>>>(d, anchors, boxes, valid, eps, mask);
}

void metrics(Assignment d, const bool* mask, const float* targets, const float* boxes,
             const int64_t* labels, const void* scores, int classes, bool fp16,
             float* overlaps, float* alignment, cudaStream_t stream) {
    dim3 grid(blocks(d.anchors), d.batch * d.targets);
    if (fp16)
        pair_metrics<<<grid, threads, 0, stream>>>(d, mask, targets, boxes, labels,
            static_cast<const __half*>(scores), classes, overlaps, alignment);
    else
        pair_metrics<<<grid, threads, 0, stream>>>(d, mask, targets, boxes, labels,
            static_cast<const float*>(scores), classes, overlaps, alignment);
}

void choose(Assignment d, const bool* mask, const float* overlaps, const float* alignment,
            const int64_t* best, int* winners, float* selected, cudaStream_t stream) {
    mark<<<blocks(d.batch * d.targets * d.topk), threads, 0, stream>>>(d, mask, best, winners);
    resolve<<<blocks(d.batch * d.anchors), threads, 0, stream>>>(d, overlaps, alignment,
                                                                 winners, selected);
}

void normalize(Assignment d, const float* overlaps, const float* alignment, const int64_t* last,
               float* max_stats, float eps, int* winners, int64_t* index, bool* foreground,
               float* weight, cudaStream_t stream) {
    int grid = blocks(d.batch * d.anchors);
    reduce_max<<<grid, threads, 0, stream>>>(d, overlaps, alignment, last, winners, max_stats);
    finish<<<grid, threads, 0, stream>>>(d, alignment, winners, max_stats, eps, index, foreground, weight);
}

}  // namespace up_metax
