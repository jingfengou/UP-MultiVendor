#include "roi_align/roi_align.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAApplyUtils.cuh>

using at::Tensor;

#define CUDA_1D_KERNEL_LOOP(i, n)                              \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
         i += blockDim.x * gridDim.x)

    template <typename scalar_t>
    __device__ scalar_t bilinear_interpolate(const scalar_t* bottom_data, const int height, const int width,
                                          scalar_t y, scalar_t x, const int index /* index for debug only*/) {
            // deal with cases that inverse elements are out of feature map boundary
            if (y < -1.0 || y > height || x < -1.0 || x > width) {
                // empty
                return 0;
            }

            if (y <= 0) {
                y = 0;
            }
            if (x <= 0) {
                x = 0;
            }

            int y_low = (int)y;
            int x_low = (int)x;
            int y_high;
            int x_high;

            if (y_low >= height - 1) {
                y_high = y_low = height - 1;
                y = (scalar_t)y_low;
            } else {
                y_high = y_low + 1;
            }

            if (x_low >= width - 1) {
                x_high = x_low = width - 1;
                x = (scalar_t)x_low;
            } else {
                x_high = x_low + 1;
            }

            scalar_t ly = y - y_low;
            scalar_t lx = x - x_low;
            scalar_t hy = 1. -ly, hx = 1. - lx;
            // do bilinear interpolation
            scalar_t v1 = bottom_data[y_low * width + x_low];
            scalar_t v2 = bottom_data[y_low * width + x_high];
            scalar_t v3 = bottom_data[y_high * width + x_low];
            scalar_t v4 = bottom_data[y_high * width + x_high];
            scalar_t w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;

            scalar_t val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

            return val;
        }

    template <typename scalar_t>
    __global__ void ROIAlignAvgForward(const bool aligned, const int nthreads, const scalar_t* bottom_data, const scalar_t spatial_scale, const int height, const int width,
                                    const int channels, const int aligned_height, const int aligned_width, const int sampling_ratio,
                                    const scalar_t* bottom_rois, scalar_t* top_data) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {
            // (n, c, ph, pw) is an element in the aligned output
            int pw = index % aligned_width;
            int ph = (index / aligned_width) % aligned_height;
            int c  = (index / aligned_width / aligned_height) % channels;
            int n  = index / aligned_width / aligned_height / channels;

            const scalar_t* offset_bottom_rois = bottom_rois + n * 5;
            int roi_batch_ind = offset_bottom_rois[0];

            // Do not using rounding; this implementation detail is critical
            scalar_t offset = aligned ? (scalar_t)0.5 : (scalar_t)0.0;
            scalar_t roi_start_w = offset_bottom_rois[1] * spatial_scale - offset;
            scalar_t roi_start_h = offset_bottom_rois[2] * spatial_scale - offset;
            scalar_t roi_end_w = offset_bottom_rois[3] * spatial_scale - offset;
            scalar_t roi_end_h = offset_bottom_rois[4] * spatial_scale - offset;

            // Force malformed ROIs to be 1x1
            scalar_t roi_width = roi_end_w - roi_start_w;
            scalar_t roi_height = roi_end_h - roi_start_h;
            if (!aligned) { // for backward-compatibility only
                roi_width = max(roi_width, (scalar_t)1.);
                roi_height = max(roi_height, (scalar_t)1.);
            }
            // scalar_t roi_width = fmaxf(roi_end_w - roi_start_w, 1.f);
            // scalar_t roi_height = fmaxf(roi_end_h - roi_start_h, 1.f);
            scalar_t bin_size_h = roi_height / aligned_height;
            scalar_t bin_size_w = roi_width / aligned_width;

            const scalar_t* offset_bottom_data =
                bottom_data + (roi_batch_ind * channels + c) * height * width;

            // We use roi_bin_grid to sample the grid and mimic integral
            int roi_bin_grid_h = (sampling_ratio > 0)
                ? sampling_ratio
                : ceil(roi_height / aligned_height); // e.g., = 2
            int roi_bin_grid_w =
                (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / aligned_width);

            // We do average (integral) pooling inside a bin
            const scalar_t count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4

            scalar_t output_val = 0.;
            for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
            {
                const scalar_t y = roi_start_h + ph * bin_size_h +
                    (iy + .5f) * bin_size_h / roi_bin_grid_h;  // e.g., 0.5, 1.5
                for (int ix = 0; ix < roi_bin_grid_w; ix++) {
                    const scalar_t x = roi_start_w + pw * bin_size_w +
                    (ix + .5f) * bin_size_w / roi_bin_grid_w;

                    scalar_t val = bilinear_interpolate(
                        offset_bottom_data, height, width, y, x, index);
                    output_val += val;
                }
            }
            output_val /= count;

            top_data[index] = output_val;
        }
    }

#ifdef UP_METAX_ROI_NHWC
__global__ void PAPAlignedForward(const float4* data, float4* out, const float* rois, int height, int width,
                                  int pooled, float scale, int count, int batch);
#endif

    int ROIAlignAvgForwardLaucher(const bool aligned, Tensor bottom_data, const float spatial_scale, const int num_rois, const int height, const int width,
                               const int channels, const int aligned_height, const int aligned_width,  const int sampling_ratio,
                               Tensor bottom_rois, Tensor top_data) {
        const int kThreadsPerBlock = 1024;
        const int output_size = num_rois * aligned_height * aligned_width * channels;
#ifdef UP_METAX_ROI_NHWC
        // All 64 lanes read four adjacent FP32 channels of one 7x7 bin.
        if (aligned && bottom_data.scalar_type() == at::kFloat &&
            channels == 256 && aligned_height == 7 && aligned_width == 7 &&
            sampling_ratio == 0 && num_rois > 0 && num_rois < 100000 &&
            bottom_data.numel() < 2147483647) {
            const c10::cuda::CUDAGuard guard(bottom_data.device());
            auto input = bottom_data.permute({0, 2, 3, 1}).contiguous();
            auto output = at::zeros({num_rois, 7, 7, 256}, top_data.options());
            const int threads = num_rois * 49 * 64;
            PAPAlignedForward<<<(threads + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
                reinterpret_cast<const float4*>(input.data_ptr<float>()),
                reinterpret_cast<float4*>(output.data_ptr<float>()),
                bottom_rois.data_ptr<float>(), height, width, aligned_height,
                spatial_scale, num_rois, bottom_data.size(0));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            top_data.copy_(output.permute({0, 3, 1, 2}));
            return 1;
        }
#endif
        cudaError_t err;

        AT_DISPATCH_FLOATING_TYPES_AND_HALF(bottom_data.scalar_type(), "roi_align_forward_cuda", ([&] {
            ROIAlignAvgForward<scalar_t><<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock>>>(
              aligned, output_size,
              bottom_data.data_ptr<scalar_t>(),
              (scalar_t)spatial_scale, height, width,
              channels, aligned_height, aligned_width, sampling_ratio,
              bottom_rois.data_ptr<scalar_t>(),
              top_data.data_ptr<scalar_t>() );
        }));
        err = cudaGetLastError();
        if(cudaSuccess != err) {
            fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
            exit( -1 );
        }

        return 1;
    }

    template <typename scalar_t>
    __device__ void bilinear_interpolate_gradient(const int height, const int width, scalar_t y, scalar_t x,
                                                  scalar_t& w1, scalar_t& w2, scalar_t& w3, scalar_t& w4,
                                                  int& x_low, int& x_high, int& y_low, int& y_high,
                                                  const int index /* index for debug only*/) {
        // deal with cases that inverse elements are out of feature map boundary
        if (y < -1.0 || y > height || x < -1.0 || x > width) {
            // empty
            w1 = w2 = w3 = w4 = 0.;
            x_low = x_high = y_low = y_high = -1;
            return;
        }

        if (y <= 0) {
            y = 0;
        }
        if (x <= 0) {
            x = 0;
        }

        y_low = (int)y;
        x_low = (int)x;

        if (y_low >= height - 1) {
            y_high = y_low = height - 1;
            y = (scalar_t)y_low;
        } else {
            y_high = y_low + 1;
        }

        if (x_low >= width - 1) {
            x_high = x_low = width - 1;
            x = (scalar_t)x_low;
        } else {
            x_high = x_low + 1;
        }

        scalar_t ly = y - y_low;
        scalar_t lx = x - x_low;
        scalar_t hy = 1. - ly, hx = 1. - lx;

        w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;

        return;
    }

#ifdef UP_METAX_ROI_NHWC
__global__ void PAPAlignedForward(const float4* data, float4* out, const float* rois, int height, int width,
                                  int pooled, float scale, int count, int batch) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int bin = tid / 64;
    int c = tid % 64;
    int n = bin / (pooled * pooled);
    if (n >= count)
        return;
    int ph = (bin / pooled) % pooled, pw = bin % pooled;
    const float* roi = rois + n * 5;
    const int b = (int)roi[0];
    if (b < 0 || b >= batch)
        return;
    const float x0 = roi[1] * scale - .5f;
    const float y0 = roi[2] * scale - .5f;
    const float rw = (roi[3] * scale - .5f) - x0;
    const float rh = (roi[4] * scale - .5f) - y0;
    const float bh = rh / pooled, bw = rw / pooled;
    const int gh = ceil(bh), gw = ceil(bw);
    float den = max(gh * gw, 1);
    float4 val = make_float4(0, 0, 0, 0);
    for (int iy = 0; iy < gh; ++iy) {
        float y = y0 + ph * bh + (iy + .5f) * bh / gh;
        for (int ix = 0; ix < gw; ++ix) {
            float x = x0 + pw * bw + (ix + .5f) * bw / gw;
            int xl, xh, yl, yh;
            float a1, a2, a3, a4;
            bilinear_interpolate_gradient(height, width, y, x, a1, a2, a3, a4, xl, xh, yl, yh, tid);
            if (xl < 0 || yl < 0 || xh < 0 || yh < 0)
                continue;
            int p1 = ((b * height + yl) * width + xl) * 64 + c;
            int p2 = p1 + (xh - xl) * 64;
            int p3 = p1 + (yh - yl) * width * 64;
            int p4 = p3 + (xh - xl) * 64;
            {
                float4 v1 = data[p1], v2 = data[p2], v3 = data[p3], v4 = data[p4];
                val.x += a1 * v1.x + a2 * v2.x + a3 * v3.x + a4 * v4.x;
                val.y += a1 * v1.y + a2 * v2.y + a3 * v3.y + a4 * v4.y;
                val.z += a1 * v1.z + a2 * v2.z + a3 * v3.z + a4 * v4.z;
                val.w += a1 * v1.w + a2 * v2.w + a3 * v3.w + a4 * v4.w;
            }
        }
    }
    out[tid] = make_float4(val.x / den, val.y / den, val.z / den, val.w / den);
}
#endif

    template <typename scalar_t, bool channels_last = false>
    __global__ void ROIAlignAvgBackward(const bool aligned, const int nthreads, const scalar_t* top_diff, const scalar_t spatial_scale, const int height, const int width,
                                     const int channels, const int aligned_height, const int aligned_width, const int sampling_ratio,
                                     scalar_t* bottom_diff, const scalar_t* bottom_rois) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {
            // With NHWC accumulation, adjacent lanes update adjacent channels
            // of the same sampled point. The incoming gradient stays NCHW.
            const int bin = channels_last ? index / channels : index;
            const int pw = bin % aligned_width;
            const int ph = (bin / aligned_width) % aligned_height;
            const int c = channels_last ? index % channels
                                        : (index / aligned_width / aligned_height) % channels;
            const int n = index / aligned_width / aligned_height / channels;

            const scalar_t* offset_bottom_rois = bottom_rois + n * 5;
            int roi_batch_ind = offset_bottom_rois[0];

            // Do not using rounding; this implementation detail is critical
            scalar_t offset = aligned ? (scalar_t)0.5 : (scalar_t)0.0;
            scalar_t roi_start_w = offset_bottom_rois[1] * spatial_scale - offset;
            scalar_t roi_start_h = offset_bottom_rois[2] * spatial_scale - offset;
            scalar_t roi_end_w = offset_bottom_rois[3] * spatial_scale - offset;
            scalar_t roi_end_h = offset_bottom_rois[4] * spatial_scale - offset;

            // Force malformed ROIs to be 1x1
            scalar_t roi_width = roi_end_w - roi_start_w;
            scalar_t roi_height = roi_end_h - roi_start_h;
            if (!aligned) { // for backward-compatibility only
                roi_width = fmaxf(roi_width, (scalar_t)1.);
                roi_height = fmaxf(roi_height, (scalar_t)1.);
            }
            scalar_t bin_size_h = roi_height / aligned_height;
            scalar_t bin_size_w = roi_width / aligned_width;

            const int pixel_stride = channels_last ? channels : 1;
            scalar_t* offset_bottom_diff = bottom_diff + roi_batch_ind * channels * height * width
                + (channels_last ? c : c * height * width);

            int top_offset = (n * channels + c) * aligned_height * aligned_width;
            const scalar_t* offset_top_diff = top_diff + top_offset;
            const scalar_t top_diff_this_bin = offset_top_diff[ph * aligned_width + pw];

            // We use roi_bin_grid to sample the grid and mimic integral
            int roi_bin_grid_h = (sampling_ratio > 0)
                ? sampling_ratio
                : ceil(roi_height / aligned_height); // e.g., = 2
            int roi_bin_grid_w =
                (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / aligned_width);

            // We do average (integral) pooling inside a bin
            const scalar_t count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4

            for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
            {
                const scalar_t y = roi_start_h + ph * bin_size_h +
                    (iy + .5f) * bin_size_h / roi_bin_grid_h; // e.g., 0.5, 1.5
                for (int ix = 0; ix < roi_bin_grid_w; ix++) {
                    const scalar_t x = roi_start_w + pw * bin_size_w +
                        (ix + .5f) * bin_size_w / roi_bin_grid_w;

                    scalar_t w1, w2, w3, w4;
                    int x_low, x_high, y_low, y_high;

                    bilinear_interpolate_gradient(
                        height, width, y, x, w1, w2, w3, w4,
                        x_low, x_high, y_low, y_high, index);

                    scalar_t g1 = top_diff_this_bin * w1 / count;
                    scalar_t g2 = top_diff_this_bin * w2 / count;
                    scalar_t g3 = top_diff_this_bin * w3 / count;
                    scalar_t g4 = top_diff_this_bin * w4 / count;

                    if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
                        atomicAdd(offset_bottom_diff + (y_low * width + x_low) * pixel_stride, g1);
                        atomicAdd(offset_bottom_diff + (y_low * width + x_high) * pixel_stride, g2);
                        atomicAdd(offset_bottom_diff + (y_high * width + x_low) * pixel_stride, g3);
                        atomicAdd(offset_bottom_diff + (y_high * width + x_high) * pixel_stride, g4);
                    } // if
                } // ix
            } // iy
        } // CUDA_1D_KERNEL_LOOP
    } // RoIAlignBackward

    int ROIAlignAvgBackwardLaucher(const bool aligned, Tensor top_diff, const float spatial_scale, const int batch_size, const int num_rois, const int height, const int width,
                                const int channels, const int aligned_height, const int aligned_width, const int sampling_ratio,
                                Tensor bottom_rois, Tensor bottom_diff) {
        // FP64 can exceed 64 registers/thread; 1024 threads then fail on A100.
        // Keep the same per-output calculation and the FP16/FP32 launch sizes.
        const int kThreadsPerBlock = top_diff.scalar_type() == at::kDouble ? 256 : 1024;
        const int output_size = num_rois * aligned_height * aligned_width * channels;
#ifdef UP_METAX_ROI_NHWC
        // Limit the extra workspace to the validated Faster R-CNN FP32 path.
        if (top_diff.scalar_type() == at::kFloat && channels == 256 &&
            aligned_height == 7 && aligned_width == 7 && sampling_ratio == 0 && output_size > 0) {
            const c10::cuda::CUDAGuard guard(top_diff.device());
            auto grad = at::zeros({batch_size, height, width, channels}, bottom_diff.options());
            const auto stream = at::cuda::getCurrentCUDAStream();
            ROIAlignAvgBackward<float, true><<<(output_size + 255) / 256, 256, 0, stream>>>(
                aligned, output_size, top_diff.data_ptr<float>(), spatial_scale, height, width,
                channels, aligned_height, aligned_width, sampling_ratio,
                grad.data_ptr<float>(), bottom_rois.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            bottom_diff.copy_(grad.permute({0, 3, 1, 2}));
            return 1;
        }
#endif
        cudaError_t err;
        AT_DISPATCH_FLOATING_TYPES_AND_HALF(top_diff.scalar_type(), "roi_align_forward_cuda", ([&] {
            ROIAlignAvgBackward<scalar_t><<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock>>>(
              aligned, output_size,
              top_diff.data_ptr<scalar_t>(), (scalar_t)spatial_scale, height, width, channels,
              aligned_height, aligned_width,  sampling_ratio,
              bottom_diff.data_ptr<scalar_t>(),
              bottom_rois.data_ptr<scalar_t>()
              );
        }));
        err = cudaGetLastError();
        if(cudaSuccess != err) {
            fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
            exit( -1 );
        }

        return 1;
    }
