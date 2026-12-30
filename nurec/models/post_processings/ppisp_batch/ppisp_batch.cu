// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The ISP operations are from the Apache-2.0 upstream header documented in README.md.
// This launcher applies per-camera calibration to a flattened pixel buffer.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <torch/extension.h>

#include "ppisp_math.cuh"

namespace {

// Apply exposure, vignetting, color and response corrections independently to each camera's pixels.
// Metadata rows contain offset, count, crop width/x/y, image width/height, sensor ID and frame ID.
__global__ void camera_batch_kernel(
    const float* exposure, const VignettingChannelParams* vignetting,
    const ColorPPISPParams* color, const CRFPPISPChannelParams* crf,
    const float3* input, float3* output, const int64_t* metadata) {
    const int64_t* camera = metadata + blockIdx.y * 9;
    const int64_t local   = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= camera[1])
        return;
    const int64_t index = camera[0] + local;
    const int sensor    = int(camera[7]);
    const int frame     = int(camera[8]);
    float3 rgb          = input[index];

    // The upstream module substitutes zero exposure/color parameters for novel
    // views when no trained controller is available. Execute those same stages.
    const ColorPPISPParams identity_color = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    apply_exposure(rgb, frame == -1 ? 0.0f : exposure[frame], rgb);
    const float2 pixel = make_float2(
        float(local % camera[2] + camera[3]) + 0.5f,
        float(local / camera[2] + camera[4]) + 0.5f);
    apply_vignetting(rgb, &vignetting[sensor * 3], pixel,
                     float(camera[5]), float(camera[6]), rgb);
    apply_color_correction_ppisp(rgb, frame == -1 ? &identity_color : &color[frame], rgb);
    apply_crf_ppisp(rgb, &crf[sensor * 3], rgb);
    output[index] = rgb;
}

} // namespace

// Validate borrowed CUDA inputs and return an owning float32 [pixels,3] output on the current stream.
// Python validates the [cameras,9] int64 layout values before this inference-only launch.
torch::Tensor ppisp_camera_batch_forward(
    const torch::Tensor& exposure, const torch::Tensor& vignetting,
    const torch::Tensor& color, const torch::Tensor& crf,
    const torch::Tensor& rgb, const torch::Tensor& metadata, int64_t max_pixels) {
    TORCH_CHECK(rgb.is_cuda() && rgb.is_contiguous() && rgb.scalar_type() == torch::kFloat32,
                "PPISP RGB must be contiguous CUDA float32.");
    TORCH_CHECK(rgb.dim() == 2 && rgb.size(1) == 3, "PPISP RGB must have shape (N, 3).");
    for (const auto& tensor : {exposure, vignetting, color, crf}) {
        TORCH_CHECK(tensor.device() == rgb.device() && tensor.is_contiguous() && tensor.scalar_type() == torch::kFloat32,
                    "PPISP parameters must be contiguous float32 on the RGB device.");
    }
    TORCH_CHECK(exposure.dim() == 1 && color.dim() == 2 && color.size(0) == exposure.size(0) && color.size(1) == 8,
                "Invalid PPISP frame parameter shapes.");
    TORCH_CHECK(vignetting.dim() == 3 && vignetting.size(1) == 3 && vignetting.size(2) == 5 && crf.dim() == 3 && crf.size(0) == vignetting.size(0) && crf.size(1) == 3 && crf.size(2) == 4,
                "Invalid PPISP camera parameter shapes.");
    TORCH_CHECK(metadata.device() == rgb.device() && metadata.is_contiguous() && metadata.scalar_type() == torch::kInt64 && metadata.dim() == 2 && metadata.size(1) == 9 && metadata.size(0) <= 65535,
                "PPISP metadata must be contiguous CUDA int64 with shape (B, 9).");
    TORCH_CHECK(max_pixels >= 0 && max_pixels <= INT_MAX, "Invalid PPISP pixel count.");
    const c10::cuda::CUDAGuard guard(rgb.device());
    auto output = torch::empty_like(rgb);
    if (rgb.numel() == 0 || metadata.size(0) == 0)
        return output;
    const dim3 block(256);
    const dim3 grid((max_pixels + 255) / 256, metadata.size(0));
    camera_batch_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        exposure.data_ptr<float>(),
        reinterpret_cast<const VignettingChannelParams*>(vignetting.data_ptr<float>()),
        reinterpret_cast<const ColorPPISPParams*>(color.data_ptr<float>()),
        reinterpret_cast<const CRFPPISPChannelParams*>(crf.data_ptr<float>()),
        reinterpret_cast<const float3*>(rgb.data_ptr<float>()),
        reinterpret_cast<float3*>(output.data_ptr<float>()),
        metadata.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
