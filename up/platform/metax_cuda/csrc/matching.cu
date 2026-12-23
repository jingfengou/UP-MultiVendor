#include "matching.h"

namespace up_metax {
namespace {
struct Rect {
    float left, top, right, bottom;
};

__device__ Rect corners(const float* v) {
    float w = v[2] * .5f, h = v[3] * .5f;
    return {v[0] - w, v[1] - h, v[0] + w, v[1] + h};
}

__device__ bool valid(Rect a) {
    return a.right >= a.left && a.bottom >= a.top;
}

__device__ float area(Rect a) {
    return (a.right - a.left) * (a.bottom - a.top);
}

__device__ float generalized(Rect a, Rect b) {
    float dx = fminf(a.right, b.right) - fmaxf(a.left, b.left);
    float dy = fminf(a.bottom, b.bottom) - fmaxf(a.top, b.top);
    float common = fmaxf(dx, 0.f) * fmaxf(dy, 0.f);
    float both = area(a) + area(b) - common;
    float w = fmaxf(a.right, b.right) - fminf(a.left, b.left);
    float h = fmaxf(a.bottom, b.bottom) - fminf(a.top, b.top);
    float cover = fmaxf(w, 0.f) * fmaxf(h, 0.f);
    return common / both - (cover - both) / cover;
}

// A row corresponds to one target in its own image, not every image in the
// minibatch. The last B rows preserve the original GIoU check for predictions
// in images with no targets. Any invalid row returns to the reference path.
__global__ void cost_rows(Matching d, const float* prob, const float* boxes,
                          const int64_t* labels, const float* targets, const float* distances, float* costs) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= d.queries) return;
    int t = blockIdx.y, layer = blockIdx.z;
    int row = layer * (d.targets + d.batch) + t;
    int image = t - d.targets;
    if (image < 0) {
        image = 0;
        while (t >= d.end[image]) ++image;
    }
    int i = (layer * d.batch + image) * d.queries + q;
    const float* pred = boxes + i * 4;
    float* out = costs + row * d.queries + q;
    Rect a = corners(pred);
    if (t >= d.targets) {
        *out = valid(a) ? 0.f : nanf("");
        return;
    }
    const float* target = targets + t * 4;
    Rect b = corners(target);
    int64_t label = labels[t];
    if (label < 0 || label >= d.classes || !valid(b)) {
        *out = nanf("");
        return;
    }
    // MACA changes the cdist reduction order with shape. Keep its exact L1 result.
    float l1 = distances[i * d.targets + t];
    float score = -prob[i * d.classes + label];
    *out = d.bbox * l1 + d.category * score + d.giou * -generalized(a, b);
}
}  // namespace

void matching_cost(Matching d, const float* prob, const float* boxes,
                   const int64_t* labels, const float* targets, const float* distances, float* costs,
                   cudaStream_t stream) {
    dim3 grid((d.queries + 127) / 128, d.targets + d.batch, d.layers);
    cost_rows<<<grid, 128, 0, stream>>>(d, prob, boxes, labels, targets, distances, costs);
}
}  // namespace up_metax
