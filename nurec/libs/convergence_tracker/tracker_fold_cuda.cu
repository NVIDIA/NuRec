// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The convergence tracker's per-step fold as one fused kernel launch.
//
// The torch path (nurec/systems/convergence_tracker.py, ConvergenceTracker.fold_contribution) runs, per tracked layer,
// the sigmoid of the density logits, the contribution opacity * radius^2 * visible in several elementwise kernels and
// the lerp into the running average. Here tracker_fold_layers_kernel folds up to kMaxLayers layers in one launch
// through a small table of per-layer pointers, strides, row counts and fold weights. Each thread finds its layer in the
// table, computes the activated density inline and folds the contribution.
//
// Bitwise parity with the torch path is the target, so every float32 operation is the one torch's CUDA kernels
// perform, in their order (read from torch 2.7.0+cu128 and unchanged in torch 2.11, where the parity tests run; the
// lerp from the SASS of torch's lerp_scalar_kernel for float on sm_120):
//
//   * Products use the round-to-nearest intrinsic __fmul_rn, which nvcc never contracts into a fused multiply-add:
//     torch runs each product in its own kernel and rounds after each.
//   * torch.lerp_(end, w) for float32 compiles to d = end - self, then fma(d, w, self) when |w| < 0.5, else
//     fma(-(1 - w), d, end) (the FFMA instructions of torch's own kernel); __fmaf_rn reproduces both.
//   * torch.sigmoid for float32 is one / (one + exp(-a)) in float (ATen/native/cuda/UnarySpecialOpsKernel.cu): here
//     __fdiv_rn(1, __fadd_rn(1, expf(-x))), expf built without fast math like torch's exp kernel (same CUDA 12.8
//     libdevice).
//   * The fold weight alpha (a Python scalar) is cast to float32 once on the host, as torch casts a Python scalar for a
//     float32 kernel. Integer radii are converted with a round-to-nearest cast (static_cast<float>), as Tensor.float().

#include "tracker_fold_cuda.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace {

constexpr int kThreads     = 256;
constexpr const char* kWho = "convergence tracker fold kernel: ";
// The way out a dtype or device refusal names: the torch fold gives the same values, and every preset runs on it.
constexpr const char* kEscape = " (set NUREC_TRACKER_FOLD=torch to fold on the convergence tracker's torch path)";
// The most layers one launch folds (the table is a kernel argument; the Python side splits a longer list into several
// launches).
constexpr int kMaxLayers = 8;

// torch.lerp_ for float32 (at::native::lerp as torch's kernel compiles it).
__device__ __forceinline__ float torch_lerp(const float self, const float end, const float weight) {
    const float diff = __fsub_rn(end, self);
    if (fabsf(weight) < 0.5f) {
        return __fmaf_rn(diff, weight, self);
    }
    return __fmaf_rn(-__fsub_rn(1.0f, weight), diff, end);
}

// torch.sigmoid for float32, operation for operation (one / (one + exp(-a)) in float, each rounded on its own; expf from
// the same libdevice and flags as torch's).
__device__ __forceinline__ float torch_sigmoid(const float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// One layer of the fold.
struct FoldLayer {
    const uint8_t* visible; // the layer's update mask; nullptr when the layer was not rendered this step
    int64_t visible_stride;
    const void* radii; // the layer's per-row radii (the launch's radius type); nullptr together with visible
    int64_t radii_stride;
    const float* density; // the density logits; the opacity is torch_sigmoid of them
    int64_t density_stride;
    float* average; // the contribution running average (contiguous), lerped in place
    int64_t first;  // the layer's first index in the launch's flat range
    int64_t rows;
    float alpha;
};

struct FoldTable {
    FoldLayer layers[kMaxLayers];
    int32_t count;
    bool mask_radii; // zero the radius of a row outside the mask first (floating-point radii)
};

// The fold of every layer in the table, the opacity inline.
template <typename radius_t>
__global__ void __launch_bounds__(kThreads) tracker_fold_layers_kernel(const FoldTable table, const int64_t total) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    int layer_index = 0;
    while (layer_index + 1 < table.count && index >= table.layers[layer_index + 1].first) {
        ++layer_index;
    }
    const FoldLayer& layer = table.layers[layer_index];
    const int64_t row      = index - layer.first;
    const float opacity    = torch_sigmoid(layer.density[row * layer.density_stride]);
    bool visible           = false;
    float radius_f         = 0.0f;
    if (layer.visible != nullptr) {
        visible               = layer.visible[row * layer.visible_stride] != 0;
        const radius_t raw    = static_cast<const radius_t*>(layer.radii)[row * layer.radii_stride];
        const radius_t radius = (table.mask_radii && !visible) ? static_cast<radius_t>(0) : raw;
        radius_f              = static_cast<float>(radius);
    }
    // opacity * radius^2, then times the mask, as torch's three products (an unrendered layer: radius 0, mask false,
    // as the torch path's zero radii and empty mask give).
    const float weighted     = __fmul_rn(opacity, __fmul_rn(radius_f, radius_f));
    const float contribution = __fmul_rn(weighted, visible ? 1.0f : 0.0f);
    layer.average[row]       = torch_lerp(layer.average[row], contribution, layer.alpha);
}

// The inline opacity alone, for its parity test against torch.sigmoid.
__global__ void __launch_bounds__(kThreads)
    tracker_sigmoid_kernel(const float* __restrict__ in, const int64_t rows, float* __restrict__ out) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    out[row] = torch_sigmoid(in[row]);
}

// ------------------------------------------------------------------------------------------------ host side checks
void check_device(const torch::Tensor& tensor, const char* name, const torch::Device& device) {
    TORCH_CHECK(tensor.is_cuda(), kWho, name, " must be a CUDA tensor, got one on ", tensor.device(), kEscape);
    TORCH_CHECK(
        tensor.device() == device, kWho, name, " is on ", tensor.device(), ", the first layer's average on ", device);
}

void check_dtype(const torch::Tensor& tensor, const char* name, const torch::ScalarType dtype) {
    TORCH_CHECK(
        tensor.scalar_type() == dtype, kWho, name, " must be ", dtype, ", got ", tensor.scalar_type(), kEscape);
}

// A flat (rows,) tensor; any stride.
void check_flat(
    const torch::Tensor& tensor, const char* name, const int64_t rows, const torch::Device& device) {
    check_device(tensor, name, device);
    TORCH_CHECK(
        tensor.dim() == 1 && tensor.size(0) == rows, kWho, name, " has shape ", tensor.sizes(), ", expected (", rows,
        ")");
}

// An output written in place: float32, contiguous, (rows,).
void check_output(const torch::Tensor& tensor, const char* name, const int64_t rows, const torch::Device& device) {
    check_device(tensor, name, device);
    check_dtype(tensor, name, torch::kFloat32);
    TORCH_CHECK(
        tensor.dim() == 1 && tensor.size(0) == rows, kWho, name, " has shape ", tensor.sizes(), ", expected (", rows,
        ")");
    TORCH_CHECK(tensor.is_contiguous(), kWho, name, " must be contiguous (it is written in place)");
}

unsigned int blocks_for(const int64_t rows) {
    return static_cast<unsigned int>((rows + kThreads - 1) / kThreads);
}

} // namespace

int64_t tracker_fold_max_layers() {
    return kMaxLayers;
}

void tracker_fold_layers_cuda(
    const std::vector<std::optional<torch::Tensor>>& visible,
    const std::vector<std::optional<torch::Tensor>>& radii,
    const std::vector<torch::Tensor>& density_logit,
    const std::vector<torch::Tensor>& average,
    const std::vector<double>& alpha,
    const bool mask_radii) {
    const size_t count = average.size();
    TORCH_CHECK(
        count >= 1 && count <= static_cast<size_t>(kMaxLayers), kWho, "the fold takes 1 to ", kMaxLayers,
        " layers per launch, got ", count);
    TORCH_CHECK(
        visible.size() == count && radii.size() == count && density_logit.size() == count && alpha.size() == count,
        kWho, "the fold's per-layer lists differ in length (", count, " averages)");
    const torch::Device device = average[0].device();
    TORCH_CHECK(average[0].is_cuda(), kWho, "average 0 must be a CUDA tensor, got one on ", device, kEscape);

    FoldTable table{};
    table.count                   = static_cast<int32_t>(count);
    table.mask_radii              = mask_radii;
    bool radius_known             = false;
    torch::ScalarType radius_type = torch::kInt32;
    int64_t total                 = 0;
    for (size_t k = 0; k < count; ++k) {
        const torch::Tensor& out = average[k];
        TORCH_CHECK(out.dim() == 1, kWho, "average ", k, " has shape ", out.sizes(), ", expected (rows,)");
        const int64_t rows = out.size(0);
        check_output(out, "contribution average", rows, device);
        const torch::Tensor& density = density_logit[k];
        check_flat(density, "density_logit", rows, device);
        check_dtype(density, "density_logit", torch::kFloat32);
        FoldLayer& entry     = table.layers[k];
        entry.density        = density.data_ptr<float>();
        entry.density_stride = density.stride(0);
        entry.average        = out.data_ptr<float>();
        entry.first          = total;
        entry.rows           = rows;
        entry.alpha          = static_cast<float>(alpha[k]);
        TORCH_CHECK(
            visible[k].has_value() == radii[k].has_value(), kWho, "layer ", k,
            ": visible and radii are both given (rendered) or both None (not rendered)");
        if (visible[k].has_value()) {
            const torch::Tensor& mask = *visible[k];
            const torch::Tensor& rad  = *radii[k];
            check_flat(mask, "visible", rows, device);
            check_dtype(mask, "visible", torch::kBool);
            check_flat(rad, "radii", rows, device);
            const auto type = rad.scalar_type();
            TORCH_CHECK(
                type == torch::kInt32 || type == torch::kInt64 || type == torch::kFloat32, kWho,
                "radii must be int32, int64 or float32, got ", type, kEscape);
            TORCH_CHECK(
                !radius_known || type == radius_type, kWho, "the layers' radii differ in dtype (", radius_type, ", ",
                type, "); one launch reads one radius type");
            radius_known         = true;
            radius_type          = type;
            entry.visible        = reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>());
            entry.visible_stride = mask.stride(0);
            entry.radii          = rad.data_ptr();
            entry.radii_stride   = rad.stride(0);
        }
        total += rows;
    }
    TORCH_CHECK(total / kThreads < std::numeric_limits<int32_t>::max(), kWho, total, " rows exceed one launch's grid");
    if (total == 0) {
        return;
    }
    at::cuda::CUDAGuard device_guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto launch   = [&](auto tag) {
        using radius_t = decltype(tag);
        tracker_fold_layers_kernel<radius_t><<<blocks_for(total), kThreads, 0, stream>>>(table, total);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    switch (radius_type) {
    case torch::kInt64:
        launch(int64_t{});
        break;
    case torch::kFloat32:
        launch(float{});
        break;
    default: // int32, or no layer rendered (no radius is read)
        launch(int32_t{});
        break;
    }
}

void tracker_sigmoid_cuda(const torch::Tensor& density_logit, torch::Tensor& out) {
    TORCH_CHECK(
        density_logit.dim() == 1, kWho, "density_logit has shape ", density_logit.sizes(), ", expected (rows,)");
    const int64_t rows          = density_logit.size(0);
    const torch::Device& device = density_logit.device();
    check_device(density_logit, "density_logit", device);
    check_dtype(density_logit, "density_logit", torch::kFloat32);
    TORCH_CHECK(density_logit.is_contiguous(), kWho, "density_logit must be contiguous");
    check_output(out, "opacity", rows, device);
    TORCH_CHECK(rows / kThreads < std::numeric_limits<int32_t>::max(), kWho, rows, " rows exceed one launch's grid");
    if (rows == 0) {
        return;
    }
    at::cuda::CUDAGuard device_guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    tracker_sigmoid_kernel<<<blocks_for(rows), kThreads, 0, stream>>>(
        density_logit.data_ptr<float>(), rows, out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
