// ------------------------------------------------------------------
// Faster R-CNN
// Copyright (c) 2015 Microsoft
// Licensed under The MIT License [see fast-rcnn/LICENSE for details]
// Written by Shaoqing Ren
// ------------------------------------------------------------------
#include "nms/nms.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

using at::Tensor;
using at::Half;

#define DIVUP(m,n) ((m) / (n) + ((m) % (n) > 0))
int const threadsPerBlock = sizeof(unsigned long long int) * 8;

template <typename scalar_t>
__device__ inline scalar_t devIoU(scalar_t const * const a, scalar_t const * const b, const int offset) {
  scalar_t left = fmaxf(a[0], b[0]), right = fminf(a[2], b[2]);
  scalar_t top = fmaxf(a[1], b[1]), bottom = fminf(a[3], b[3]);
  scalar_t width = fmaxf(right - left + offset, 0.f), height = fmaxf(bottom - top + offset, 0.f);
  scalar_t interS = width * height;
  scalar_t Sa = (a[2] - a[0] + offset) * (a[3] - a[1] + offset);
  scalar_t Sb = (b[2] - b[0] + offset) * (b[3] - b[1] + offset);
  return interS / (Sa + Sb - interS);
}


template <typename scalar_t>
__global__ void nms_kernel(const int n_boxes, const scalar_t nms_overlap_thresh,
                           const scalar_t *dev_boxes, unsigned long long *dev_mask, const int offset) {
  const int row_start = blockIdx.y;
  const int col_start = blockIdx.x;

  // if (row_start > col_start) return;

  const int row_size =
        fminf(n_boxes - row_start * threadsPerBlock, threadsPerBlock);
  const int col_size =
        fminf(n_boxes - col_start * threadsPerBlock, threadsPerBlock);

  __shared__ scalar_t block_boxes[threadsPerBlock * 5];
  if (threadIdx.x < col_size) {
    block_boxes[threadIdx.x * 5 + 0] =
        dev_boxes[(threadsPerBlock * col_start + threadIdx.x) * 5 + 0];
    block_boxes[threadIdx.x * 5 + 1] =
        dev_boxes[(threadsPerBlock * col_start + threadIdx.x) * 5 + 1];
    block_boxes[threadIdx.x * 5 + 2] =
        dev_boxes[(threadsPerBlock * col_start + threadIdx.x) * 5 + 2];
    block_boxes[threadIdx.x * 5 + 3] =
        dev_boxes[(threadsPerBlock * col_start + threadIdx.x) * 5 + 3];
    block_boxes[threadIdx.x * 5 + 4] =
        dev_boxes[(threadsPerBlock * col_start + threadIdx.x) * 5 + 4];
  }
  __syncthreads();

  if (threadIdx.x < row_size) {
    const int cur_box_idx = threadsPerBlock * row_start + threadIdx.x;
    const scalar_t *cur_box = dev_boxes + cur_box_idx * 5;
    int i = 0;
    unsigned long long int t = 0;
    int start = 0;
    if (row_start == col_start) {
      start = threadIdx.x + 1;
    }
    for (i = start; i < col_size; i++) {
      if (devIoU(cur_box, block_boxes + i * 5, offset) > nms_overlap_thresh) {
        t |= 1ULL << i;
      }
    }
    const int col_blocks = DIVUP(n_boxes, threadsPerBlock);
    dev_mask[cur_box_idx * col_blocks + col_start] = t;
  }
}


void _nms(int boxes_num, Tensor boxes_dev,
          Tensor mask_dev, float nms_overlap_thresh, int offset) {

  dim3 blocks(DIVUP(boxes_num, threadsPerBlock),
              DIVUP(boxes_num, threadsPerBlock));
  dim3 threads(threadsPerBlock);
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(boxes_dev.scalar_type(), "roi_pooling_forward_cuda", ([&] {
    nms_kernel<scalar_t><<<blocks, threads>>>(boxes_num,
                                  nms_overlap_thresh,
                                  boxes_dev.data_ptr<scalar_t>(),
                                  (unsigned long long *)mask_dev.data_ptr<long>(),
                                  offset);
  }));
}

// Presorted UP proposals and detections. Label zero is padding.
// Keep the same FP32 arithmetic and threshold as the original UP kernel.
namespace {
using Word = unsigned long long;

__global__ void grouped_pairs(const float* boxes, const int* labels, int count,
                              int words, float threshold, int offset, Word* masks) {
  const int tile = blockIdx.x;
  if (tile < blockIdx.y) return;
  const int lane = threadIdx.x;
  const int row = blockIdx.y * threadsPerBlock + lane;
  const int col = tile * threadsPerBlock + lane;
  const int64_t base = static_cast<int64_t>(blockIdx.z) * count;
  __shared__ float coords[threadsPerBlock * 4];
  __shared__ int classes[threadsPerBlock];
  if (col < count) {
    classes[lane] = labels[base + col];
    for (int j = 0; j < 4; ++j)
      coords[4 * lane + j] = boxes[4 * (base + col) + j];
  }
  __syncthreads();
  if (row >= count) return;
  const int cls = labels[base + row];
  const int first = tile == blockIdx.y ? lane + 1 : 0;
  const int last = min(threadsPerBlock, count - tile * threadsPerBlock);
  Word bits = 0;
  for (int i = first; i < last; ++i) {
    if (cls == classes[i] && devIoU(boxes + 4 * (base + row), coords + 4 * i, offset) > threshold)
      bits |= 1ULL << i;
  }
  masks[(base + row) * words + tile] = bits;
}

__global__ void grouped_select(const Word* masks, const int* labels, int count,
                               int words, int limit, Word* removed, bool* keep) {
  const int64_t base = static_cast<int64_t>(blockIdx.x) * count;
  removed += static_cast<int64_t>(blockIdx.x) * words;
  int accepted = 0;
  for (int w = 0; w < words; ++w) {
    Word current = removed[w];
    __syncthreads();
    for (int i = 0; i < threadsPerBlock && w * threadsPerBlock + i < count; ++i) {
      const int64_t row = base + w * threadsPerBlock + i;
      if (!labels[row] || (current & (1ULL << i))) continue;
      if (threadIdx.x == 0) keep[row] = true;
      if (++accepted == limit) return;
      for (int j = w + threadIdx.x; j < words; j += blockDim.x)
        removed[j] |= masks[row * words + j];
      __syncthreads();
      current = removed[w];
      __syncthreads();
    }
  }
}
}  // namespace

Tensor grouped_nms_mask(Tensor boxes, Tensor labels, float threshold, int offset, int limit) {
  TORCH_CHECK(boxes.is_cuda() && boxes.device() == labels.device());
  TORCH_CHECK(boxes.is_contiguous() && labels.is_contiguous());
  TORCH_CHECK(boxes.scalar_type() == at::kFloat && labels.scalar_type() == at::kInt);
  TORCH_CHECK(boxes.dim() == 3 && boxes.size(2) == 4 && labels.dim() == 2 &&
              labels.size(0) == boxes.size(0) && labels.size(1) == boxes.size(1));
  TORCH_CHECK((offset == 0 || offset == 1) && threshold >= 0 && threshold <= 1);
  TORCH_CHECK(boxes.size(0) <= 65535 && boxes.size(1) <= 65535 * threadsPerBlock && limit > 0);
  const c10::cuda::CUDAGuard guard(boxes.device());
  const int batch = boxes.size(0), count = boxes.size(1);
  const int words = DIVUP(count, threadsPerBlock);
  auto keep = at::zeros({batch, count}, labels.options().dtype(at::kBool));
  if (!batch || !count) return keep;
  auto masks = at::empty({batch, count, words}, labels.options().dtype(at::kLong));
  auto removed = at::zeros({batch, words}, masks.options());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto* bits = reinterpret_cast<Word*>(masks.data_ptr<int64_t>());
  grouped_pairs<<<dim3(words, words, batch), threadsPerBlock, 0, stream>>>(
      boxes.data_ptr<float>(), labels.data_ptr<int>(), count, words, threshold, offset, bits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  grouped_select<<<batch, threadsPerBlock, 0, stream>>>(
      bits, labels.data_ptr<int>(), count, words, limit,
      reinterpret_cast<Word*>(removed.data_ptr<int64_t>()), keep.data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return keep;
}
