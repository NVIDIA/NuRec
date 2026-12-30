// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "transform.h"

#include <ku/common.cuh>

#include <ATen/Context.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

namespace {
constexpr int THREADS             = 128;
constexpr float kNormalizeEpsilon = 1e-12f; // torch.nn.functional.normalize default

struct Inputs {
    int64_t gaussian_count, track_count, basis_count, total_knot_count, query_count;
    const float *positions, *logits, *rotation_6d, *translations;
    const int32_t* track_ids;
    const int64_t *track_start_timestamps_us, *track_end_timestamps_us,
        *track_num_knots, *track_knot_offsets, *query_timestamps_us;
};

struct Interval {
    int64_t lower, upper;
    float alpha;
};

__device__ Interval interval(const Inputs& p, int64_t track) {
    const int64_t duration_us = p.track_end_timestamps_us[track] - p.track_start_timestamps_us[track];
    int64_t elapsed_us        = p.query_timestamps_us[p.query_count == 1 ? 0 : track] - p.track_start_timestamps_us[track];
    elapsed_us                = elapsed_us < 0 ? 0 : (elapsed_us > duration_us ? duration_us : elapsed_us);
    const float fraction      = duration_us > 0 ? float(elapsed_us) / float(duration_us) : 0.f;
    const float position      = fraction * float(p.track_num_knots[track] - 1);
    const int64_t lower       = int64_t(floorf(position));
    const int64_t upper       = lower + 1 < p.track_num_knots[track] ? lower + 1 : p.track_num_knots[track] - 1;
    const Interval result{p.track_knot_offsets[track] + lower, p.track_knot_offsets[track] + upper, position - float(lower)};
    CUDA_KERNEL_ASSERT(result.lower >= 0 && result.upper < p.total_knot_count);
    return result;
}

__device__ float lerp(float a, float b, float alpha) {
    // Match torch.lerp's choice of endpoint to avoid cancellation near alpha=1.
    return alpha < .5f ? a + alpha * (b - a) : b - (1.f - alpha) * (b - a);
}

__device__ float basis(const float* values, int dimensions, int d, int64_t b, const Inputs& p,
                       const Interval& t) {
    return lerp(values[(t.lower * p.basis_count + b) * dimensions + d],
                values[(t.upper * p.basis_count + b) * dimensions + d], t.alpha);
}

__device__ float3 load_float3(const float* values) {
    return make_float3(values[0], values[1], values[2]);
}

__device__ void store_float3(float* values, float3 value) {
    values[0] = value.x;
    values[1] = value.y;
    values[2] = value.z;
}

template <typename Vector>
__device__ Vector normalize_clamped(Vector value, float& norm) {
    norm = sqrtf(dot(value, value));
    return value / fmaxf(norm, kNormalizeEpsilon);
}

template <typename Vector>
__device__ Vector normalize_clamped_backward(Vector normalized, float norm, Vector gradient) {
    const float projection = norm >= kNormalizeEpsilon ? dot(normalized, gradient) : 0.f;
    return (gradient - normalized * projection) / fmaxf(norm, kNormalizeEpsilon);
}

struct Rotation6DState {
    Mat3 matrix;
    float3 second_axis;
    float first_norm, second_norm, projection;
};

__device__ Rotation6DState rotation_6d_to_matrix(const float* rotation) {
    Rotation6DState state;
    const float3 first_axis = load_float3(rotation) + make_float3(1.f, 0.f, 0.f);
    state.second_axis       = load_float3(rotation + 3) + make_float3(0.f, 1.f, 0.f);
    state.matrix[0]         = normalize_clamped(first_axis, state.first_norm);
    state.projection        = dot(state.matrix[0], state.second_axis);
    state.matrix[1]         = normalize_clamped(state.second_axis - state.projection * state.matrix[0], state.second_norm);
    state.matrix[2]         = cross(state.matrix[0], state.matrix[1]);
    return state;
}

__device__ void rotation_6d_to_matrix_backward(const Rotation6DState& state, const Mat3& grad_matrix, float* grad_blended_rotation_6d) {
    const float3 first = state.matrix[0], second = state.matrix[1];
    float3 grad_first            = grad_matrix[0] + cross(second, grad_matrix[2]);
    const float3 grad_second     = grad_matrix[1] + cross(grad_matrix[2], first);
    const float3 grad_orthogonal = normalize_clamped_backward(second, state.second_norm, grad_second);
    const float grad_projection  = dot(grad_orthogonal, first);
    store_float3(grad_blended_rotation_6d + 3, grad_orthogonal - first * grad_projection);
    grad_first -= state.projection * grad_orthogonal + state.second_axis * grad_projection;
    store_float3(grad_blended_rotation_6d, normalize_clamped_backward(first, state.first_norm, grad_first));
}

struct QuaternionState {
    float4 value;
    float norm;
    int branch;
};

__device__ QuaternionState matrix_to_quaternion(const Mat3& matrix) {
    QuaternionState state;
    const float trace = matrix[0].x + matrix[1].y + matrix[2].z;
    // Strict comparisons preserve argmax's first-index tie breaking.
    float best   = matrix[0].x;
    state.branch = 0;
    if (matrix[1].y > best) {
        best         = matrix[1].y;
        state.branch = 1;
    }
    if (matrix[2].z > best) {
        best         = matrix[2].z;
        state.branch = 2;
    }
    if (trace > best)
        state.branch = 3;
    float4 candidate;
    switch (state.branch) {
    case 0:
        candidate = make_float4(1.f - trace + 2.f * matrix[0].x, matrix[1].x + matrix[0].y,
                                matrix[2].x + matrix[0].z, matrix[2].y - matrix[1].z);
        break;
    case 1:
        candidate = make_float4(matrix[0].y + matrix[1].x, 1.f - trace + 2.f * matrix[1].y,
                                matrix[2].y + matrix[1].z, matrix[0].z - matrix[2].x);
        break;
    case 2:
        candidate = make_float4(matrix[0].z + matrix[2].x, matrix[1].z + matrix[2].y,
                                1.f - trace + 2.f * matrix[2].z, matrix[1].x - matrix[0].y);
        break;
    default:
        candidate = make_float4(matrix[2].y - matrix[1].z, matrix[0].z - matrix[2].x,
                                matrix[1].x - matrix[0].y, 1.f + trace);
    }
    state.value = normalize_clamped(candidate, state.norm);
    return state;
}

__device__ Mat3 matrix_to_quaternion_backward(const QuaternionState& state, float4 gradient) {
    const float4 g = normalize_clamped_backward(state.value, state.norm, gradient);
    switch (state.branch) {
    case 0:
        return Mat3{make_float3(g.x, g.y, g.z), make_float3(g.y, -g.x, -g.w), make_float3(g.z, g.w, -g.x)};
    case 1:
        return Mat3{make_float3(-g.y, g.x, g.w), make_float3(g.x, g.y, g.z), make_float3(-g.w, g.z, -g.y)};
    case 2:
        return Mat3{make_float3(-g.z, -g.w, g.x), make_float3(g.w, -g.z, g.y), make_float3(g.x, g.y, g.z)};
    default:
        return Mat3{make_float3(g.w, -g.z, g.y), make_float3(g.z, g.w, -g.x), make_float3(-g.y, g.x, g.w)};
    }
}

__device__ void accumulate_knot_gradient(cg::coalesced_group peers, float contribution, float* total) {
    const float sum = cg::reduce(peers, contribution, cg::plus<float>());
    if (peers.thread_rank() == 0)
        atomicAdd(total, sum);
}

__global__ void distribute_knot_gradients_kernel(Inputs p, float* grad_rotation_6d, float* grad_translations) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= p.track_count * p.basis_count * 9)
        return;
    const int64_t track = index / (p.basis_count * 9), b = (index / 9) % p.basis_count;
    const Interval t = interval(p, track);
    if (t.lower == t.upper)
        return;
    const int component  = index % 9;
    const int dimensions = component < 6 ? 6 : 3, d = component < 6 ? component : component - 6;
    float* gradients    = component < 6 ? grad_rotation_6d : grad_translations;
    const int64_t lower = (t.lower * p.basis_count + b) * dimensions + d;
    const int64_t upper = (t.upper * p.basis_count + b) * dimensions + d;
    // Disjoint packed track ranges let the zeroed lower slots hold unweighted totals.
    const float total = gradients[lower];
    gradients[lower]  = (1.f - t.alpha) * total;
    gradients[upper]  = t.alpha * total;
}

struct BlendState {
    float rotation_6d[6], translation[3];
    float maximum, denominator;
};

// Recompute small per-row intermediates in backward instead of storing a large
// per-Gaussian autograd graph. The packed trajectories stay shared across rows.
// Cache the common 12-basis softmax in registers; other counts retain the generic path.
// CachedBases == 0 uses the runtime basis count and recomputes weights.
template <int CachedBases>
__device__ BlendState blend(const Inputs& p, int64_t row, const Interval& t) {
    const int64_t basis_count = CachedBases ? CachedBases : p.basis_count;
    float weights[CachedBases ? CachedBases : 1];
    BlendState state{};
    state.maximum = -INFINITY;
#pragma unroll
    for (int64_t b = 0; b < basis_count; ++b)
        state.maximum = fmaxf(state.maximum, p.logits[row * p.basis_count + b]);
#pragma unroll
    for (int64_t b = 0; b < basis_count; ++b) {
        const float weight = expf(p.logits[row * p.basis_count + b] - state.maximum);
        state.denominator += weight;
        if constexpr (CachedBases)
            weights[b] = weight;
    }
#pragma unroll
    for (int64_t b = 0; b < basis_count; ++b) {
        const float weight = CachedBases ? weights[b] : expf(p.logits[row * p.basis_count + b] - state.maximum);
        const float w      = weight / state.denominator;
#pragma unroll
        for (int d = 0; d < 6; ++d)
            state.rotation_6d[d] += w * basis(p.rotation_6d, 6, d, b, p, t);
#pragma unroll
        for (int d = 0; d < 3; ++d)
            state.translation[d] += w * basis(p.translations, 3, d, b, p, t);
    }
    return state;
}

template <int CachedBases>
__global__ void transform_forward_kernel(Inputs p, float* positions, float* quaternions, bool return_offsets) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= p.gaussian_count)
        return;
    const int64_t track = p.track_ids[row];
    CUDA_KERNEL_ASSERT(track >= 0 && track < p.track_count);
    const BlendState blended         = blend<CachedBases>(p, row, interval(p, track));
    const Rotation6DState rotation   = rotation_6d_to_matrix(blended.rotation_6d);
    const QuaternionState quaternion = matrix_to_quaternion(rotation.matrix);
    const float3 position            = load_float3(p.positions + row * 3);
    float3 transformed               = apply_matrix(rotation.matrix, position) + load_float3(blended.translation);
    if (return_offsets) {
        // Preserve the rounding of the former separate subtraction kernel.
        transformed = make_float3(__fsub_rn(transformed.x, position.x), __fsub_rn(transformed.y, position.y), __fsub_rn(transformed.z, position.z));
    }
    store_float3(positions + row * 3, transformed);
    quaternions[row * 4]     = quaternion.value.x;
    quaternions[row * 4 + 1] = quaternion.value.y;
    quaternions[row * 4 + 2] = quaternion.value.z;
    quaternions[row * 4 + 3] = quaternion.value.w - 1.f;
}

__global__ void transform_backward_kernel(Inputs p, const float* grad_transformed_positions, const float* grad_quaternion_offsets,
                                          float* grad_positions, float* grad_logits, float* grad_rotation_6d, float* grad_translations, bool return_offsets) {
    const int64_t row   = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t track = row < p.gaussian_count ? p.track_ids[row] : -1;
    // Partition before tail lanes return. Each track group shares its knot interval and alpha.
    const auto peers = cg::labeled_partition(cg::tiled_partition<32>(cg::this_thread_block()), track);
    if (row >= p.gaussian_count)
        return;
    CUDA_KERNEL_ASSERT(track >= 0 && track < p.track_count);
    const Interval t                 = interval(p, track);
    const BlendState blended         = blend<0>(p, row, t);
    const Rotation6DState rotation   = rotation_6d_to_matrix(blended.rotation_6d);
    const QuaternionState quaternion = matrix_to_quaternion(rotation.matrix);
    const float3 position            = load_float3(p.positions + row * 3);
    const float3 grad_position       = load_float3(grad_transformed_positions + row * 3);
    const float4 grad_quaternion     = make_float4(grad_quaternion_offsets[row * 4], grad_quaternion_offsets[row * 4 + 1], grad_quaternion_offsets[row * 4 + 2], grad_quaternion_offsets[row * 4 + 3]);
    const Mat3 grad_matrix           = Mat3{grad_position.x * position, grad_position.y * position, grad_position.z * position} + matrix_to_quaternion_backward(quaternion, grad_quaternion);
    float3 grad_input_position       = apply_matrix(transpose_matrix(rotation.matrix), grad_position);
    if (return_offsets) {
        grad_input_position = make_float3(__fsub_rn(grad_input_position.x, grad_position.x), __fsub_rn(grad_input_position.y, grad_position.y), __fsub_rn(grad_input_position.z, grad_position.z));
    }
    store_float3(grad_positions + row * 3, grad_input_position);
    float grad_blended_rotation_6d[6];
    rotation_6d_to_matrix_backward(rotation, grad_matrix, grad_blended_rotation_6d);
    // Preserve the six-term accumulation order used by the softmax derivative.
    float mean = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d)
        mean += grad_blended_rotation_6d[d] * blended.rotation_6d[d];
    mean += dot(grad_position, load_float3(blended.translation));
    for (int64_t b = 0; b < p.basis_count; ++b) {
        const float w     = expf(p.logits[row * p.basis_count + b] - blended.maximum) / blended.denominator;
        float grad_weight = 0;
#pragma unroll
        for (int d = 0; d < 6; ++d) {
            grad_weight += grad_blended_rotation_6d[d] * basis(p.rotation_6d, 6, d, b, p, t);
            accumulate_knot_gradient(peers, w * grad_blended_rotation_6d[d],
                                     grad_rotation_6d + (t.lower * p.basis_count + b) * 6 + d);
        }
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            grad_weight += grad_transformed_positions[row * 3 + d] * basis(p.translations, 3, d, b, p, t);
            accumulate_knot_gradient(peers, w * grad_transformed_positions[row * 3 + d],
                                     grad_translations + (t.lower * p.basis_count + b) * 3 + d);
        }
        grad_logits[row * p.basis_count + b] = w * (grad_weight - mean);
    }
}

void check(const at::Tensor& value, at::Device device, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(value.device() == device && value.scalar_type() == dtype && value.is_contiguous(),
                "Motion transform tensors must be contiguous, on one CUDA device, with the expected dtype");
    TORCH_CHECK(value.sizes() == shape, "Unexpected motion transform shape: ", value.sizes(), " expected ", shape);
}

Inputs checked_inputs(const at::Tensor& positions, const at::Tensor& logits,
                      const at::Tensor& rotation_6d, const at::Tensor& translations,
                      const at::Tensor& track_ids, const at::Tensor& track_start_timestamps_us,
                      const at::Tensor& track_end_timestamps_us, const at::Tensor& track_num_knots,
                      const at::Tensor& track_knot_offsets, const at::Tensor& query_timestamps_us) {
    TORCH_CHECK(positions.is_cuda() && positions.dim() == 2 && logits.dim() == 2 && rotation_6d.dim() == 3 && track_start_timestamps_us.dim() == 1,
                "Invalid motion transform input dimensions/device");
    const auto device            = positions.device();
    const int64_t gaussian_count = positions.size(0), basis_count = logits.size(1),
                  total_knot_count = rotation_6d.size(0), track_count = track_start_timestamps_us.size(0);
    TORCH_CHECK(basis_count > 0, "Expected at least one motion basis");
    check(positions, device, at::kFloat, {gaussian_count, 3});
    check(logits, device, at::kFloat, {gaussian_count, basis_count});
    check(rotation_6d, device, at::kFloat, {total_knot_count, basis_count, 6});
    check(translations, device, at::kFloat, {total_knot_count, basis_count, 3});
    check(track_ids, device, at::kInt, {gaussian_count});
    check(track_start_timestamps_us, device, at::kLong, {track_count});
    check(track_end_timestamps_us, device, at::kLong, {track_count});
    check(track_num_knots, device, at::kLong, {track_count});
    check(track_knot_offsets, device, at::kLong, {track_count});
    TORCH_CHECK(query_timestamps_us.dim() == 0 || (query_timestamps_us.dim() == 1 && query_timestamps_us.size(0) == track_count),
                "Motion-basis timestamps must be scalar or one per track");
    check(query_timestamps_us, device, at::kLong, query_timestamps_us.sizes());
    return {gaussian_count, track_count, basis_count, total_knot_count, query_timestamps_us.numel(), positions.data_ptr<float>(), logits.data_ptr<float>(),
            rotation_6d.data_ptr<float>(), translations.data_ptr<float>(), track_ids.data_ptr<int32_t>(),
            track_start_timestamps_us.data_ptr<int64_t>(), track_end_timestamps_us.data_ptr<int64_t>(), track_num_knots.data_ptr<int64_t>(),
            track_knot_offsets.data_ptr<int64_t>(), query_timestamps_us.data_ptr<int64_t>()};
}
} // namespace

void transform_forward(const at::Tensor& positions, const at::Tensor& logits,
                       const at::Tensor& rotation_6d, const at::Tensor& translations,
                       const at::Tensor& track_ids, const at::Tensor& track_start_timestamps_us,
                       const at::Tensor& track_end_timestamps_us, const at::Tensor& track_num_knots,
                       const at::Tensor& track_knot_offsets, const at::Tensor& query_timestamps_us,
                       const at::Tensor& transformed_positions,
                       const at::Tensor& quaternion_offsets, bool return_offsets) {
    const Inputs p = checked_inputs(positions, logits, rotation_6d, translations, track_ids, track_start_timestamps_us, track_end_timestamps_us, track_num_knots, track_knot_offsets, query_timestamps_us);
    check(transformed_positions, positions.device(), at::kFloat, {p.gaussian_count, 3});
    check(quaternion_offsets, positions.device(), at::kFloat, {p.gaussian_count, 4});
    if (p.gaussian_count == 0)
        return;
    const c10::cuda::CUDAGuard guard(positions.device());
    const auto kernel = p.basis_count == 12 ? transform_forward_kernel<12> : transform_forward_kernel<0>;
    kernel<<<div_round_up<int64_t>(p.gaussian_count, THREADS), THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        p, transformed_positions.data_ptr<float>(), quaternion_offsets.data_ptr<float>(), return_offsets);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void transform_backward(const at::Tensor& positions, const at::Tensor& logits,
                        const at::Tensor& rotation_6d, const at::Tensor& translations,
                        const at::Tensor& track_ids, const at::Tensor& track_start_timestamps_us,
                        const at::Tensor& track_end_timestamps_us, const at::Tensor& track_num_knots,
                        const at::Tensor& track_knot_offsets, const at::Tensor& query_timestamps_us,
                        const at::Tensor& grad_transformed_positions,
                        const at::Tensor& grad_quaternion_offsets,
                        const at::Tensor& grad_positions, const at::Tensor& grad_logits,
                        const at::Tensor& grad_rotation_6d, const at::Tensor& grad_translations, bool return_offsets) {
    const Inputs p    = checked_inputs(positions, logits, rotation_6d, translations, track_ids, track_start_timestamps_us, track_end_timestamps_us, track_num_knots, track_knot_offsets, query_timestamps_us);
    const auto device = positions.device();
    check(grad_transformed_positions, device, at::kFloat, {p.gaussian_count, 3});
    check(grad_quaternion_offsets, device, at::kFloat, {p.gaussian_count, 4});
    check(grad_positions, device, at::kFloat, positions.sizes());
    check(grad_logits, device, at::kFloat, logits.sizes());
    check(grad_rotation_6d, device, at::kFloat, rotation_6d.sizes());
    check(grad_translations, device, at::kFloat, translations.sizes());
    if (p.gaussian_count == 0)
        return;
    at::globalContext().alertNotDeterministic("motion_basis_transform_backward");
    const c10::cuda::CUDAGuard guard(device);
    transform_backward_kernel<<<div_round_up<int64_t>(p.gaussian_count, THREADS), THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        p, grad_transformed_positions.data_ptr<float>(), grad_quaternion_offsets.data_ptr<float>(),
        grad_positions.data_ptr<float>(), grad_logits.data_ptr<float>(), grad_rotation_6d.data_ptr<float>(),
        grad_translations.data_ptr<float>(), return_offsets);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    distribute_knot_gradients_kernel<<<div_round_up<int64_t>(p.track_count * p.basis_count * 9, THREADS), THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        p, grad_rotation_6d.data_ptr<float>(), grad_translations.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
