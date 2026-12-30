// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "apps/av/aux_gen/mask2former/device_utils.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/Lerp.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cfloat>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <cuda/ptx>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>
#include <optional>

namespace {
constexpr int kClasses           = 20;
constexpr int kReductionWidth    = 4;
constexpr int kFloatKeyBits      = std::numeric_limits<uint32_t>::digits;
constexpr uint32_t kFloatSignBit = uint32_t{1} << (kFloatKeyBits - 1);

// The deployed Mask2Former has twenty classes. Return one pixel's entropy of the
// logits load(0..19), keeping probabilities in registers, and reproduce the pinned
// PyTorch spatial-softmax and four-accumulator sum ordering. With kLabels, also write
// *label_out, the argmax with torch.argmax ties: first maximum, first NaN.
template <bool kLabels, typename Load>
__device__ __forceinline__ float categorical_entropy_pixel(Load const& load, uint8_t* label_out) {
    float values[kClasses];
    float maximum = -FLT_MAX;
    float best    = 0.0f;
    int label     = 0;
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        values[c] = load(c);
        maximum   = isnan(values[c]) ? values[c] : fmaxf(maximum, values[c]);
        if constexpr (kLabels) {
            if (c == 0 || (!isnan(best) && !(values[c] <= best))) {
                best  = values[c];
                label = c;
            }
        }
    }
    if constexpr (kLabels)
        *label_out = static_cast<uint8_t>(label);
    float denominator = 0.0f;
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        values[c]   = expf(values[c] - maximum);
        denominator = __fadd_rn(denominator, values[c]);
    }
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        float const p = values[c] / denominator;
        values[c]     = isnan(p) ? p : p > 0.0f ? __fmul_rn(-p, logf(p))
                                                : 0.0f;
    }
    float sums[kReductionWidth] = {};
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        sums[c % kReductionWidth] = __fadd_rn(sums[c % kReductionWidth], values[c]);
    }
    // At large spatial extents all block lanes map to outputs, not classes.
    return __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
}

template <bool kLabels>
__global__ void categorical_entropy_kernel(float const* logits, float* output, uint8_t* labels, int64_t pixels) {
    int64_t const pixel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= pixels)
        return;
    output[pixel] = categorical_entropy_pixel<kLabels>(
        [&](int c) { return logits[static_cast<int64_t>(c) * pixels + pixel]; }, kLabels ? labels + pixel : nullptr);
}
} // namespace

// Inference-only, contiguous FP32 [20,H,W] -> preallocated FP32 [H,W] and optional UINT8 [H,W] labels.
// The specialization matches PyTorch's vectorized four-way reduction domain.
void categorical_entropy_out(at::Tensor const& logits, at::Tensor const& output, std::optional<at::Tensor> const& labels) {
    constexpr int kMinVectorizedPixels = 128;
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 3 &&
                    logits.size(0) == kClasses && logits.is_contiguous(),
                "entropy requires contiguous CUDA FP32 [20,H,W]");
    auto const pixels = logits.size(1) * logits.size(2);
    TORCH_CHECK(pixels >= kMinVectorizedPixels && pixels % kReductionWidth == 0, "entropy requires a vectorized spatial reduction");
    TORCH_CHECK(output.device() == logits.device() && output.scalar_type() == at::kFloat &&
                    output.is_contiguous() && output.sizes() == logits.sizes().slice(1),
                "invalid entropy output");
    TORCH_CHECK(!logits.requires_grad(), "entropy native kernel supports inference only");
    TORCH_CHECK(!labels || (labels->device() == logits.device() && labels->scalar_type() == at::kByte &&
                            labels->is_contiguous() && labels->sizes() == output.sizes()),
                "invalid entropy labels");
    c10::cuda::CUDAGuard guard(logits.device());
    constexpr int threads = 256;
    auto stream           = at::cuda::getCurrentCUDAStream(logits.get_device());
    auto const blocks     = (pixels + threads - 1) / threads;
    if (labels)
        categorical_entropy_kernel<true><<<blocks, threads, 0, stream>>>(
            logits.const_data_ptr<float>(), output.mutable_data_ptr<float>(), labels->mutable_data_ptr<uint8_t>(), pixels);
    else
        categorical_entropy_kernel<false><<<blocks, threads, 0, stream>>>(
            logits.const_data_ptr<float>(), output.mutable_data_ptr<float>(), nullptr, pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Refine two order-statistic ranks through 11 + 11 + 10 float-key bits.
// Histogram counts are 64-bit; no full-size sorting or index buffers are needed.
constexpr int quantile_threads = 256;
using QuantileCount            = unsigned long long;
struct QuantileState {
    uint32_t prefix[2];
    QuantileCount rank[2];
    uint32_t common, any_nan;
    float weight;
};
// Map FP32 values to increasing unsigned keys, reserving the maximum for NaNs.
__device__ uint32_t ordered_float_key(float x) {
    if (isnan(x))
        return std::numeric_limits<uint32_t>::max();
    uint32_t bits = __float_as_uint(x);
    return bits & kFloatSignBit ? ~bits : bits ^ kFloatSignBit;
}
// Invert an ordered key; the reserved NaN key reconstructs a quiet NaN.
__device__ float float_from_key(uint32_t key) {
    return __uint_as_float(key & kFloatSignBit ? key ^ kFloatSignBit : ~key);
}
// One thread initializes zero-based neighboring ranks and the FP32 interpolation weight.
__global__ void initialize_quantile(QuantileState* state, QuantileCount lower, QuantileCount upper, float weight) {
    state->prefix[0] = state->prefix[1] = 0;
    state->rank[0]                      = lower;
    state->rank[1]                      = upper;
    state->common                       = 1;
    state->any_nan                      = 0;
    state->weight                       = weight;
}
// Count the next Bits of input keys matching state prefixes; Shift counts the
// unprocessed low bits. Each CTA visits pixels with a grid stride, accumulates
// in shared memory, then merges into the caller-zeroed global_hist.
template <int Bits, int Shift>
__global__ void quantile_histogram(const float* input, int64_t pixels, QuantileState* state, QuantileCount* global_hist) {
    constexpr int bins = 1 << Bits;
    extern __shared__ QuantileCount local_hist[];
    uint32_t const prefix0 = state->prefix[0], prefix1 = state->prefix[1];
    bool const common = prefix0 == prefix1;
    int const slots   = common ? bins : 2 * bins;
    // Freeze this choice before the two selector CTAs update their prefixes.
    if (blockIdx.x == 0 && threadIdx.x == 0)
        state->common = common;
    for (int i = threadIdx.x; i < slots; i += blockDim.x)
        local_hist[i] = 0;
    __syncthreads();
    for (int64_t pixel = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; pixel < pixels;
         pixel += int64_t(blockDim.x) * gridDim.x) {
        uint32_t const key = ordered_float_key(input[pixel]);
        int slot           = -1;
        if constexpr (Bits + Shift == kFloatKeyBits) {
            slot = int((key >> Shift) & (bins - 1));
        } else {
            uint32_t const previous = key >> (Bits + Shift);
            if (previous == prefix0)
                slot = int((key >> Shift) & (bins - 1));
            else if (!common && previous == prefix1)
                slot = bins + int((key >> Shift) & (bins - 1));
        }
        unsigned const peers = __match_any_sync(__activemask(), static_cast<unsigned>(slot));
        if (slot >= 0 && int(threadIdx.x % warpSize) == __ffs(peers) - 1)
            atomicAdd(local_hist + slot, static_cast<QuantileCount>(__popc(peers)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < slots; i += blockDim.x) {
        QuantileCount const count = local_hist[i];
        if (count)
            atomicAdd(global_hist + i, count);
    }
}
// One CTA per neighboring rank scans hist and refines its state prefix/rank.
// First also records NaN presence; hist contains completed prefix counts.
template <int Bits, bool First>
__global__ void select_quantile_bins(const QuantileCount* hist, QuantileState* state) {
    constexpr int bins = 1 << Bits, items = bins / quantile_threads;
    using Scan = cub::BlockScan<QuantileCount, quantile_threads>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ QuantileCount rank;
    __shared__ uint32_t prefix;
    int const target = blockIdx.x;
    int const offset = state->common ? 0 : target * bins;
    if (threadIdx.x == 0) {
        rank   = state->rank[target];
        prefix = state->prefix[target];
        if constexpr (First)
            if (target == 0)
                state->any_nan = hist[bins - 1] != 0;
    }
    __syncthreads();
    QuantileCount counts[items], sums[items];
#pragma unroll
    for (int i = 0; i < items; ++i)
        counts[i] = hist[offset + threadIdx.x * items + i];
    Scan(storage).InclusiveSum(counts, sums);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        QuantileCount const before = sums[i] - counts[i];
        if (before <= rank && rank < sums[i]) {
            state->prefix[target] = (prefix << Bits) | (threadIdx.x * items + i);
            state->rank[target]   = rank - before;
        }
    }
}
// Interpolate selected values with pinned Torch rounding at every input size.
__device__ float quantile_value(const QuantileState& state) {
    float const lower = float_from_key(state.prefix[0]), upper = float_from_key(state.prefix[1]);
    return state.any_nan ? CUDART_NAN_F : at::native::lerp(lower, upper, state.weight);
}

// Return device-resident selection state for the 90th percentile of entropy.
// Enqueue reductions on the current stream using bounded temporary storage.
at::Tensor histogram_quantile_state(at::Tensor const& entropy) {
    int64_t const pixels = entropy.numel();
    // Three passes cover every ordered FP32 key bit with <=2048 bins per rank.
    constexpr int radix_bits = 11;
    constexpr int tail_bits  = kFloatKeyBits - 2 * radix_bits;
    constexpr int bins       = 1 << radix_bits;
    // Extend Torch's FP32 rank rule beyond its 2^24-element API limit.
    constexpr float quantile  = 0.90f;
    float const index         = quantile * static_cast<float>(pixels - 1);
    QuantileCount const lower = static_cast<QuantileCount>(index);
    QuantileCount const upper = static_cast<QuantileCount>(ceilf(index));
    auto state_tensor         = at::empty({static_cast<int64_t>(sizeof(QuantileState))}, entropy.options().dtype(at::kByte));
    auto counts               = at::empty({2 * bins}, entropy.options().dtype(at::kLong));
    auto* state               = reinterpret_cast<QuantileState*>(state_tensor.mutable_data_ptr<uint8_t>());
    auto* hist                = reinterpret_cast<QuantileCount*>(counts.mutable_data_ptr<int64_t>());
    auto stream               = at::cuda::getCurrentCUDAStream();
    initialize_quantile<<<1, 1, 0, stream>>>(state, lower, upper, static_cast<float>(index - lower));
    // Bound histogram contention and schedule enough work for large images.
    constexpr int pixels_per_block = 4096;
    constexpr int max_blocks       = 1024;
    int const blocks               = static_cast<int>(std::min<int64_t>((pixels + pixels_per_block - 1) / pixels_per_block, max_blocks));
    C10_CUDA_CHECK(cudaMemsetAsync(hist, 0, counts.nbytes(), stream));
    quantile_histogram<radix_bits, radix_bits + tail_bits><<<blocks, quantile_threads, bins * sizeof(QuantileCount), stream>>>(entropy.const_data_ptr<float>(), pixels, state, hist);
    select_quantile_bins<radix_bits, true><<<2, quantile_threads, 0, stream>>>(hist, state);
    C10_CUDA_CHECK(cudaMemsetAsync(hist, 0, counts.nbytes(), stream));
    quantile_histogram<radix_bits, tail_bits><<<blocks, quantile_threads, 2 * bins * sizeof(QuantileCount), stream>>>(entropy.const_data_ptr<float>(), pixels, state, hist);
    select_quantile_bins<radix_bits, false><<<2, quantile_threads, 0, stream>>>(hist, state);
    C10_CUDA_CHECK(cudaMemsetAsync(hist, 0, counts.nbytes(), stream));
    quantile_histogram<tail_bits, 0><<<blocks, quantile_threads, bins * sizeof(QuantileCount), stream>>>(entropy.const_data_ptr<float>(), pixels, state, hist);
    select_quantile_bins<tail_bits, false><<<2, quantile_threads, 0, stream>>>(hist, state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return state_tensor;
}

// The threshold is device-resident. Fuse mask, label cast and both masked
// logits assignments, avoiding boolean indexing and its dynamic index buffers.
// Each thread owns one of pixels labels/mask values and the corresponding logits
// column; predictions and entropy are read-only, and update_logits gates writes.
template <typename label_t, bool update_logits>
__global__ void uncertainty_filter_kernel(float* logits, label_t const* predictions, float const* entropy,
                                          QuantileState const* quantile,
                                          uint8_t building_id, uint8_t* labels, bool* mask, int64_t pixels) {
    int64_t const pixel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= pixels)
        return;
    float const threshold = quantile_value(*quantile);
    bool const uncertain  = entropy[pixel] > threshold;
    mask[pixel]           = uncertain;
    labels[pixel]         = uncertain ? building_id : static_cast<uint8_t>(predictions[pixel]);
    if constexpr (update_logits) {
        if (uncertain) {
#pragma unroll
            for (int c = 0; c < kClasses; ++c)
                logits[static_cast<int64_t>(c) * pixels + pixel] = c == building_id ? 1.0f : 0.0f;
        }
    }
}

// Select the two ranks of entropy's 90th percentile with refining histograms, then write labels (building_id where
// uncertain, otherwise predictions, which may alias labels) and mask on the current stream. Non-null logits [20,H,W]
// get the building_id one-hot vector in their uncertain columns.
void filter_uncertain(float* logits, at::Tensor const& predictions, int64_t building_id, at::Tensor const& entropy,
                      at::Tensor const& labels, at::Tensor const& mask) {
    int64_t const pixels      = entropy.numel();
    auto const quantile_state = histogram_quantile_state(entropy);
    constexpr int threads     = 256;
    auto const blocks         = (pixels + threads - 1) / threads;
    auto stream               = at::cuda::getCurrentCUDAStream(entropy.get_device());
    AT_DISPATCH_INTEGRAL_TYPES(predictions.scalar_type(), "mask2former_uncertainty", [&] {
        if (logits) {
            uncertainty_filter_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(
                logits, predictions.const_data_ptr<scalar_t>(), entropy.const_data_ptr<float>(),
                reinterpret_cast<QuantileState const*>(quantile_state.const_data_ptr<uint8_t>()), static_cast<uint8_t>(building_id),
                labels.mutable_data_ptr<uint8_t>(), mask.mutable_data_ptr<bool>(), pixels);
        } else {
            uncertainty_filter_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(
                logits, predictions.const_data_ptr<scalar_t>(), entropy.const_data_ptr<float>(),
                reinterpret_cast<QuantileState const*>(quantile_state.const_data_ptr<uint8_t>()), static_cast<uint8_t>(building_id),
                labels.mutable_data_ptr<uint8_t>(), mask.mutable_data_ptr<bool>(), pixels);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

// Full inference postprocessing on the caller's stream. Select the two ranks
// with refining histograms, then fuse interpolation with uncertainty filtering.
// logits is CUDA FP32 [20,H,W]; pred_labels is integral [1,H,W], or absent to use
// the logits argmax written into labels. Write entropy FP32, labels uint8, and mask
// bool [H,W] on that device. Only estimate_logits overwrites uncertain logits
// columns with the building_id one-hot vector.
void mask2former_postprocess_out(at::Tensor const& logits, std::optional<at::Tensor> const& pred_labels, int64_t building_id,
                                 bool estimate_logits, at::Tensor const& entropy, at::Tensor const& labels,
                                 at::Tensor const& mask) {
    TORCH_CHECK(!pred_labels || (pred_labels->device() == logits.device() && pred_labels->is_contiguous() &&
                                 pred_labels->dim() == 3 && pred_labels->size(0) == 1 &&
                                 pred_labels->sizes().slice(1) == logits.sizes().slice(1) &&
                                 at::isIntegralType(pred_labels->scalar_type(), false)),
                "invalid predicted labels");
    TORCH_CHECK(building_id >= 0 && building_id < kClasses, "invalid building class");
    TORCH_CHECK(labels.device() == logits.device() && labels.scalar_type() == at::kByte &&
                    labels.is_contiguous() && labels.sizes() == logits.sizes().slice(1),
                "invalid labels output");
    TORCH_CHECK(mask.device() == logits.device() && mask.scalar_type() == at::kBool &&
                    mask.is_contiguous() && mask.sizes() == labels.sizes(),
                "invalid mask output");
    c10::cuda::CUDAGuard guard(logits.device());
    categorical_entropy_out(logits, entropy, pred_labels ? std::nullopt : std::optional<at::Tensor>(labels));
    // Without pred_labels, predictions alias labels; each filter thread reads its pixel before writing it.
    filter_uncertain(estimate_logits ? logits.mutable_data_ptr<float>() : nullptr, pred_labels ? *pred_labels : labels,
                     building_id, entropy, labels, mask);
}

namespace {
// Mask2Former's final resize (TensorRT LINEAR / HALF_PIXEL) of the 20-class FP32 logits to the frame size, fused with
// categorical_entropy_pixel<true>: labels and entropy are written in one pass without the frame-size logits. No
// floating-point atomics, workspace or approximate intrinsics; every division yields its IEEE (div.rn) quotient.
constexpr int kStrip           = 128;         // output columns per block of the column kernel, one per thread
constexpr int kBandRows        = 32;          // output rows per block of the column kernel (vertical tap table size)
constexpr int kMinBlocks       = 4;           // resident column-kernel blocks per SM (register budget)
constexpr int kProductionPlane = 1024 * 2048; // the engine's static resize input plane (4 * plane = 2^23 bytes)
constexpr int kWarpSize        = 32;
constexpr unsigned kFullWarp   = 0xffffffffu; // every lane of a warp, for warp collectives

// in / out rounded once to FP32 (IEEE division, as __fdiv_rn), computed on the host once per launch.
inline float tap_scale(int in, int out) {
    return static_cast<float>(in) / static_cast<float>(out);
}

// One output coordinate: TensorRT's LINEAR / HALF_PIXEL source position, clamped at 0, two taps and the weight of
// the second. scale is tap_scale(in, out).
__device__ __forceinline__ void source_taps(int d, int in, float scale, int& i0, int& i1, float& lambda) {
    float s = __fmaf_rn(scale, __fadd_rn(static_cast<float>(d), 0.5f), -0.5f);
    s       = fmaxf(s, 0.0f);
    i0      = static_cast<int>(floorf(s));
    lambda  = __fsub_rn(s, static_cast<float>(i0));
    if (i0 > in - 1)
        i0 = in - 1;
    i1 = i0 + 1 < in ? i0 + 1 : in - 1;
}

// TensorRT's interpolation between two taps.
__device__ __forceinline__ float lerp(float a, float b, float lambda) {
    return __fmaf_rn(lambda, __fsub_rn(b, a), a);
}

// low FP32 [20,h,w] -> full FP32 [20,out_h,out_w] by TensorRT's LINEAR / HALF_PIXEL formula, explicitly rounded
// (arch-independent); equal to TensorRT's resize before Blackwell.
__global__ void upsample_logits_kernel(float const* low, float* full, int low_h, int low_w, int out_h, int out_w,
                                       float scale_y, float scale_x) {
    int64_t const pixels = static_cast<int64_t>(out_h) * out_w;
    int64_t const index  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pixels * kClasses)
        return;
    int const x = static_cast<int>(index % out_w);
    int const y = static_cast<int>((index / out_w) % out_h);
    int const c = static_cast<int>(index / pixels);
    int y0, y1, x0, x1;
    float ly, lx;
    source_taps(y, low_h, scale_y, y0, y1, ly);
    source_taps(x, low_w, scale_x, x0, x1, lx);
    float const* p     = low + static_cast<int64_t>(c) * low_h * low_w;
    float const top    = lerp(p[static_cast<int64_t>(y0) * low_w + x0], p[static_cast<int64_t>(y0) * low_w + x1], lx);
    float const bottom = lerp(p[static_cast<int64_t>(y1) * low_w + x0], p[static_cast<int64_t>(y1) * low_w + x1], lx);
    full[index]        = lerp(top, bottom, ly);
}

// Coordinates are computed once per output column and reloaded only when the source rows change (shorter register
// lifetimes across the entropy arithmetic): x0 (bit 31: taps not adjacent) and the bits of the weight lx.
__device__ __forceinline__ void store_column(int2* p, int x0, float lx) {
    store_shared_int2(p, make_int2(x0, __float_as_int(lx)));
}

__device__ __forceinline__ int2 load_column(int2 const* p) {
    return load_shared_int2(p);
}

// Bits and scale of logf's argument tests (libdevice __nv_logf) and of its range reduction: positive infinity (finite
// iff the bits are below it), the mantissa bias 0x3f2aaaab (2/3 rounded) whose subtraction moves the bin boundaries
// to the exponent field, the exponent mask, the exponent field of bin -4, and 2^23, which scales subnormals to normal.
constexpr unsigned kPositiveInfinityBits     = 0x7f800000u;
constexpr unsigned kLogMantissaBiasBits      = 0x3f2aaaabu;
constexpr unsigned kLogExponentMask          = 0xff800000u;
constexpr unsigned kLogBinMinusFourBits      = 0xfe000000u;
constexpr float kSubnormalNormalizationScale = 0x1p23f;

// Bin -4 starts at 2^-4 * 2/3, rounded up. The reciprocal ceiling reserves headroom for
// expf and division rounding so every probability stays below the bin's excluded upper endpoint.
constexpr float kLogBinMinusFourMinProbability = 0x1.555556p-5f;
constexpr float kLogBinMinusFourMaxReciprocal  = 0x1.55554p-4f;

// logf(p) for a positive normal p (with kBinMinusFour, also in logf's range-reduction bin -4), stated in the form of
// logf's own argument tests (subnormal scaling, non-finite argument, zero argument) so the compiler drops their
// never-taken branches; every arithmetic operation of logf is still performed. The caller establishes the
// precondition; it is not checked. The assumptions stay with the logf they inform: the generated code depends on it.
template <bool kBinMinusFour>
__device__ __forceinline__ float log_positive_normal(float p) {
    if (p < FLT_MIN)
        __builtin_unreachable();
    if (!(__float_as_uint(p) < kPositiveInfinityBits))
        __builtin_unreachable();
    if (p == 0.0f)
        __builtin_unreachable();
    if constexpr (kBinMinusFour) {
        if (((__float_as_uint(p) - kLogMantissaBiasBits) & kLogExponentMask) != kLogBinMinusFourBits)
            __builtin_unreachable();
    }
    return logf(p);
}

// logf(p) for a positive finite p, which may be subnormal (logf keeps its subnormal scaling); otherwise as above.
__device__ __forceinline__ float log_positive_finite(float p) {
    float const scaled = p < FLT_MIN ? p * kSubnormalNormalizationScale : p;
    if (!(__float_as_uint(scaled) < kPositiveInfinityBits))
        __builtin_unreachable();
    if (scaled == 0.0f)
        __builtin_unreachable();
    return logf(p);
}

// Pass the fast-path state by value and instantiate its fold to retain the scalar tail's CUDA 12.8 SASS.
struct EntropyAccumulators {
    float sums[kReductionWidth];
};
template <int i = 1>
__device__ __forceinline__ float fold_accumulators(float result, EntropyAccumulators acc) {
    if constexpr (i == kReductionWidth)
        return result;
    else
        return fold_accumulators<i + 1>(__fadd_rn(result, acc.sums[i]), acc);
}
template <int c, bool kFromFirst, typename Term, typename... Rest>
__device__ __forceinline__ float accumulate_terms(EntropyAccumulators acc, Term const& term, float p, Rest... rest) {
    auto& sums                = acc.sums;
    float const value         = term(p);
    sums[c % kReductionWidth] = kFromFirst && c < kReductionWidth ? value : __fadd_rn(sums[c % kReductionWidth], value);
    if constexpr (sizeof...(rest) != 0)
        return accumulate_terms<c + 1, kFromFirst>(acc, term, rest...);
    else
        return fold_accumulators(sums[0], acc);
}

// Keep fast-path probabilities scalar until their assumptions have been applied.
template <bool kFromFirst, typename Term, typename... Probabilities>
__device__ __forceinline__ float sum_by_reduction_width(Term const& term, float p, Probabilities... rest) {
    static_assert(sizeof...(rest) + 1 == kClasses);
    return accumulate_terms<0, kFromFirst>(EntropyAccumulators{}, term, p, rest...);
}

// Accumulate class c into c % kReductionWidth, then combine the accumulators from left to right.
template <bool kFromFirst, typename Term>
__device__ __forceinline__ float sum_by_reduction_width(Term const& term, float const (&p)[kClasses]) {
    float sums[kReductionWidth] = {};
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        float const value         = term(p[c]);
        sums[c % kReductionWidth] = kFromFirst && c < kReductionWidth ? value : __fadd_rn(sums[c % kReductionWidth], value);
    }
    float result = sums[0];
#pragma unroll
    for (int i = 1; i < kReductionWidth; ++i)
        result = __fadd_rn(result, sums[i]);
    return result;
}

// categorical_entropy_pixel's probability tail for p[c] = values[c] / denominator: values[c] = isnan(p) ? p : p > 0 ?
// __fmul_rn(-p, logf(p)) : 0, accumulated by c % 4 and combined as ((s0 + s1) + s2) + s3. Here each p is +0, positive
// (at most 1) or NaN. The term is computed as __fmul_rn(-p, logf(a)) with a = p > 0 ? p : 1, which is that sequence's
// term for every p > 0 and NaN for a NaN p (NaN * logf(1)), as there; for p = +0 it is -0 * logf(1) = -0
// instead of +0, which leaves the accumulator unchanged: an accumulator starts at +0 and only ever adds terms that are
// positive, +-0 or NaN, so it is never -0, and x + -0 == x + +0 for every such x. _normal: no p is subnormal.
// _normal<true>: every nonzero p also lies in logf's range-reduction bin -4 and there is no NaN; a = 2^-4 (bin -4)
// stands in for p = +0, whose term -0 * logf(2^-4) = +0 is again the sequence's.
// kPositiveOnly specializes the fast path: no zero substitution, and accumulators start from their first term.
template <bool kBinMinusFour, bool kPositiveOnly = false, typename... Probabilities>
__device__ __forceinline__ float entropy_tail_normal(Probabilities const&... p) {
    constexpr float kStandIn = kBinMinusFour ? 0x1p-4f : 1.0f; // logf argument for p = +0 (or NaN: d = 0, never kBin)
    return sum_by_reduction_width<kPositiveOnly>([](float q) {
        float a = q;
        if constexpr (!kPositiveOnly)
            a = q > 0.0f ? q : kStandIn;
        return __fmul_rn(-q, log_positive_normal<kBinMinusFour>(a));
    },
                                                 p...);
}

__device__ __forceinline__ float entropy_tail_finite(float const (&p)[kClasses]) {
    return sum_by_reduction_width<false>([](float q) {
        float const a = q > 0.0f ? q : 1.0f;
        return __fmul_rn(-q, log_positive_finite(a));
    },
                                         p);
}

// The largest of the values (none NaN) and the first class equal to it. The largest does not depend on the order of
// the fmaxf calls (max.f32 also orders +0 above -0), so it is reduced as a tree; the first class equal to it is found
// in the first group of four classes whose maximum equals it, then that group's first pair whose maximum equals it,
// then the first of the two if it is equal.
__device__ __forceinline__ int first_largest(float const (&v)[kClasses], float& largest) {
    float m[kClasses / 2];
#pragma unroll
    for (int i = 0; i < kClasses / 2; ++i)
        m[i] = fmaxf(v[2 * i], v[2 * i + 1]);
    float g[kClasses / 4];
#pragma unroll
    for (int j = 0; j < kClasses / 4; ++j)
        g[j] = fmaxf(m[2 * j], m[2 * j + 1]);
    largest       = fmaxf(fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3])), g[4]);
    int group     = 4;
    float pair_lo = m[8], first_lo = v[16], first_hi = v[18];
#pragma unroll
    for (int j = 3; j >= 0; --j) {
        group    = g[j] == largest ? j : group;
        pair_lo  = g[j] == largest ? m[2 * j] : pair_lo;
        first_lo = g[j] == largest ? v[4 * j] : first_lo;
        first_hi = g[j] == largest ? v[4 * j + 2] : first_hi;
    }
    bool const low    = pair_lo == largest;
    float const first = low ? first_lo : first_hi;
    return 4 * group + (low ? 0 : 2) + (first == largest ? 0 : 1);
}

// Column path: categorical_entropy_pixel's sequence; IEEE divisions with a shared reciprocal where div.rn takes its fast path.
__device__ __forceinline__ void entropy_compact(float (&values)[kClasses], int& label_out, float& entropy_out) {
    // categorical_entropy_pixel scans the classes in order: maximum = isnan(v) ? v : fmaxf(maximum, v) from -FLT_MAX, and the label
    // moves to class c when best is not NaN and !(v <= best). So the label is the first NaN if there is one (it moves to
    // a NaN, then never again), and otherwise the first value greater than every earlier one, i.e. the first value
    // equal to the largest value. Without NaNs, the maximum is the largest value or -FLT_MAX, whichever is larger,
    // independent of the order of the fmaxf calls (max.f32 also orders +0 above -0), so it is reduced as a tree; with a
    // NaN, that NaN's own expf(v - maximum) is NaN for any maximum, so the denominator and the entropy are NaN either way.
    float largest;
    int label = first_largest(values, largest);
#pragma unroll
    for (int c = kClasses - 1; c >= 0; --c) // the first NaN, if any
        label = isnan(values[c]) ? c : label;
    float const maximum = fmaxf(largest, -FLT_MAX);
    float denominator   = 0.0f;
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        values[c]   = expf(values[c] - maximum);
        denominator = __fadd_rn(denominator, values[c]);
    }
    label_out = label;
    // A NaN denominator (a NaN or +inf among the values; otherwise every expf(v - maximum) <= 1 and the denominator
    // is finite) makes every p = values[c] / denominator NaN, so the isnan(p) selection makes every term
    // NaN and the entropy NaN: those 20 divisions (each an IEEE slow path) and logarithms cannot change the result.
    if (isnan(denominator)) {
        entropy_out = denominator;
        return;
    }
    // After the NaN return every remaining numerator is in [0, 1] and the denominator is 0 (all values -inf) or in
    // [1, 20] (the largest value's own expf(0) is 1).
    unsigned const active = __activemask();
    float const rcp       = __frcp_rn(denominator);
    // When every numerator of every active lane is 0 or at least 2^-100, each division is quotient_rn's (a numerator
    // >= 2^-100 over d in [1, 20] keeps every operand, remainder and quotient of div.rn's fast path far from the
    // subnormal range, in quotient_rn's range; 0 / d gives q0 = rem = 0 and +0; a zero denominator (all
    // values -inf) gives r = +inf and NaN quotients, as 0 / 0 does). (bits - 1 wraps for +0, so it passes.) Every
    // quotient is then +0, NaN or a positive normal number, whose terms entropy_tail_normal computes (with no +0
    // quotient it gives the same bits as the bare -p * logf(p) tail: each accumulator starts at +0 and 0 + t == t).
    // One test covers both the all-positive and the zero-tolerant case.
    unsigned smallest = 0xffffffffu;
#pragma unroll
    for (int c = 0; c < kClasses; ++c)
        smallest = min(smallest, __float_as_uint(values[c]) - 1u);
    if (__all_sync(active, smallest >= 0x0d7fffffu)) {
#pragma unroll
        for (int c = 0; c < kClasses; ++c)
            values[c] = quotient_rn(values[c], denominator, rcp);
        // Every quotient is +0, NaN or a normal number in [2^-105, 1]. As in entropy_fast, with rcp <= 0x3daaaaa0 and
        // the smallest nonzero numerator (bits smallest + 1) >= 0x3d2aaaab * d rounded up, every nonzero quotient lies
        // in logf's bin -4 (and a zero denominator, the only NaN source here, gives rcp = +inf and fails the first test).
        bool const bin_minus_four =
            rcp <= kLogBinMinusFourMaxReciprocal &&
            __uint_as_float(smallest + 1u) >= __fmul_ru(kLogBinMinusFourMinProbability, denominator);
        if (__all_sync(active, bin_minus_four)) {
            entropy_out = entropy_tail_normal<true>(values);
            return;
        }
        entropy_out = entropy_tail_normal<false>(values);
        return;
    }
    // Some numerators are tiny (0 < e < 2^-100): every quotient is the IEEE quotient by quotient_ieee.
#pragma unroll
    for (int c = 0; c < kClasses; ++c)
        values[c] = quotient_ieee(values[c], denominator, rcp);
    entropy_out = entropy_tail_finite(values);
}

struct PixelResult {
    float entropy;
    int label;
};

// The per-pixel sequence of categorical_entropy_kernel<true> for a pixel whose 20 values are all finite with
// 0 <= v < 2 + 2^-21 (every lerped source-row value is +0 or positive and below 2, checked per source row from the
// bits interp_row returns; a vertical lerp fma(ly, RN(b - a), a) of two such rows stays +0 or positive, since
// RN(b - a) >= -a, and below 2 + 2^-21). Without NaNs:
// - the NaN-propagating sequential maximum is the maximum of the set, which does not depend on the order of the
//   fmaxf calls (max.f32 also orders +0 above -0), so it is reduced as a tree;
// - "first value greater than every earlier one" is the first value equal to the maximum: the first group of four
//   whose maximum equals it, then that group's first pair whose maximum equals it, then the first of the two if equal;
// - every v - maximum > -4.0001, so every expf(v - maximum) is in [0.018, 1], the denominator is in [1, 20] and every
//   p = expf(..) / denominator is a positive normal number (>= 9e-4): the sequence selects __fmul_rn(-p, logf(p)).
// log_positive_normal states that last fact in the form of logf's own argument tests (libdevice __nv_logf: subnormal
// scaling, non-finite argument, zero argument), so the compiler drops those never-taken branches of logf. Every
// arithmetic operation of the sequence is still performed, in its class order.

template <typename... Probabilities>
__device__ __forceinline__ float entropy_fast_probabilities(float maximum, float denominator,
                                                            float rcp, Probabilities... p) {
    static_assert(sizeof...(p) == kClasses);
    // logf's range reduction splits its argument a as m * 2^k with m in [2/3, 4/3), k = ((bits(a) - 0x3f2aaaab) >> 23).
    // When every quotient of every lane of the warp has the same k = -4 (a in [2^-4 * 2/3, 2^-4 * 4/3), bits in
    // [0x3d2aaaab, 0x3daaaaab)), that k is stated, so each logf's exponent extraction folds to the constant; every
    // other operation of logf is unchanged. The upper end is shown below. For the lower end, every
    // value is +0 or positive on this path, so every x = RN(v - maximum) >= -maximum (RN is monotonic) and
    // e = expf(x) >= e^x * (1 - 2^-22) >= e^-maximum * (1 - 2^-22) (expf is within 2 ulp; e^x is increasing). For
    // M = maximum >= 0, e^-M >= T(M), its cubic Taylor polynomial at 1/2 (the remainder e^-xi * (M - 1/2)^4 / 24 is not
    // negative); T's coefficients e^-1/2 * (79/48, -13/8, 3/4, -1/6) are rounded toward -inf and T is evaluated by
    // Horner's rule with FMAs rounded down, so (M >= 0) every partial result and the bound stay below the exact ones.
    // With that bound >= 0x3d2aaaab * d (product rounded up), every p >= RN(bound / d) >= 0x3d2aaaab (division and
    // rounding are monotonic).
    float const taylor         = __fmaf_rd(maximum, __fmaf_rd(maximum, __fmaf_rd(maximum, -0x1.9e0eecp-4f, 0x1.d1d0c6p-2f), -0x1.f8a22ep-1f),
                                           0x1.ff1a68p-1f);
    float const smallest_bound = __fmul_rd(taylor, 0x1.fffff8p-1f); // * (1 - 2^-22)
    // Upper end (exact test instead of denominator >= 12.5): rcp = RN(1 / d) >= (1 / d)(1 - 2^-24) and every
    // e <= 1 + 2^-22 (expf is within 2 ulp of e^x <= 1), so every e / d <= rcp * (1 + 2^-21) < rcp + 8 ulp(rcp)
    // (rcp < 2^-3) and p = RN(e / d) <= rcp + 8 ulp: rcp <= 0x3daaaaa0 keeps every p below 0x3daaaaab.
    bool const bin_minus_four = rcp <= __uint_as_float(0x3daaaaa0u) &&
                                smallest_bound >= __fmul_ru(__uint_as_float(0x3d2aaaabu), denominator);
    return __all_sync(kFullWarp, bin_minus_four)
               ? entropy_tail_normal<true, true>(p...)
               : entropy_tail_normal<false, true>(p...);
}

// Accumulate expf results in class order while retaining each as an independent scalar pack element.
// The fixed arity is checked before expanding the independent IEEE quotients into the probability tail.
template <int kClass = 0, typename... Exponentials>
__device__ __forceinline__ float entropy_fast_classes(float const (&v)[kClasses], float maximum,
                                                      float denominator, Exponentials... e) {
    if constexpr (kClass == kClasses) {
        static_assert(sizeof...(e) == kClasses);
        float const rcp = __frcp_rn(denominator);
        return entropy_fast_probabilities(maximum, denominator, rcp, quotient_rn(e, denominator, rcp)...);
    } else {
        float const current = expf(v[kClass] - maximum);
        float const next    = kClass == 0 ? current : __fadd_rn(denominator, current);
        return entropy_fast_classes<kClass + 1>(v, maximum, next, e..., current);
    }
}

__device__ __forceinline__ PixelResult entropy_fast(float const (&v)[kClasses]) {
    float maximum;
    int const label = first_largest(v, maximum);
    return {entropy_fast_classes(v, maximum, 0.0f), label};
}

// Horizontal lerps of one source row for all classes. Returns the OR of the 20 results' bit patterns: bit 30 is clear
// iff every result is finite with |v| < 2 (a NaN or infinity in any tap, even one with weight 0, makes its lerp NaN
// or infinite). adjacent (warp-uniform): x1 == x0 + 1. plane = h * w (C * h * w < 2^31). kPlane != 0 is a
// compile-time plane size with 4 * kPlane <= 2^23: classes 2k and 2k + 1 then share one address (the even class is
// reached with the load's immediate offset -4 * kPlane bytes).
template <int kPlane>
__device__ __forceinline__ unsigned interp_row(float const* __restrict__ low, int plane, int row, int w, int x0, int x1,
                                               float lx, bool adjacent, float (&out)[kClasses]) {
    float const* q = low + static_cast<int64_t>(row) * w + x0;
    int const dx   = x1 - x0;
    unsigned bits  = 0;
    if constexpr (kPlane != 0) {
        if (adjacent) {
            q += plane; // class 1 (plane == kPlane; the runtime stride keeps each step one wide multiply-add)
#pragma unroll
            for (int c = 0; c < kClasses; c += 2) {
                float a0, b0, a1, b1;
                load_readonly_class_pair_l2_256b<kPlane>(q, a0, b0, a1, b1);
                out[c]     = lerp(a0, b0, lx);
                out[c + 1] = lerp(a1, b1, lx);
                bits |= __float_as_uint(out[c]) | __float_as_uint(out[c + 1]);
                q += 2 * plane;
            }
            return bits;
        }
    }
    if (adjacent) {
#pragma unroll
        for (int c = 0; c < kClasses; ++c) {
            float a, b;
            load_readonly_taps_l2_256b<true>(q, 1, a, b);
            out[c] = lerp(a, b, lx);
            bits |= __float_as_uint(out[c]);
            q += plane;
        }
    } else {
#pragma unroll
        for (int c = 0; c < kClasses; ++c) {
            float a, b;
            load_readonly_taps_l2_256b<false>(q, dx, a, b);
            out[c] = lerp(a, b, lx);
            bits |= __float_as_uint(out[c]);
            q += plane;
        }
    }
    return bits;
}

// Rows [0, split) are cut into bands of early_rows, rows [split, out_h) into bands of late_rows; the early bands come
// first in block order, so the last blocks to start are short and the GPU drains evenly.
// Early bands are launched group-interleaved: launch slot l runs band (l % groups) * group_bands + l / groups, so the
// bands resident at the same time are far apart and each band is launched about when the band above it finishes (its
// first source rows are that band's last ones, still in L2).
// A band boundary at output row y is moved down to the first of the next kAlign rows whose source row y0 differs from
// the row above it (where the vertical taps advance), if any: the two bands then share one source row instead of two.
// Both bands compute the same boundary from the same nominal row, so the bands still partition the output rows.
// Each warp evaluates the candidate rows of both boundaries at once: lanes 4j + i (j = 0: begin, 1: end) take row
// y - 1 + i; an advance at row y + k (k < kAlign, y + k < out_h) is lane 4j + k + 1's y0 differing from its left
// neighbour's (the row above). Called by full warps.
constexpr int kAlign = 3;
__device__ __forceinline__ void band_boundaries(int begin, int end, int out_h, int h, float scale_y, int& aligned_begin,
                                                int& aligned_end) {
    unsigned const lane = cuda::ptx::get_sreg_laneid();
    int const i         = static_cast<int>(lane & 3u);
    int const y         = (lane & 4u) ? end : begin;
    int const row       = y - 1 + i;
    int y0, y1;
    float ly;
    source_taps(min(max(row, 0), out_h - 1), h, scale_y, y0, y1, ly);
    int const above         = __shfl_up_sync(kFullWarp, y0, 1);
    bool const advance      = i != 0 && row < out_h && y0 != above;
    unsigned const found    = __ballot_sync(kFullWarp, advance);
    unsigned const at_begin = (found >> 1) & 7u, at_end = (found >> 5) & 7u;
    aligned_begin = begin <= 0 || begin >= out_h || at_begin == 0 ? begin : begin + __ffs(at_begin) - 1;
    aligned_end   = end <= 0 || end >= out_h || at_end == 0 ? end : end + __ffs(at_end) - 1;
}

struct BandPlan {
    int early_rows, late_rows, split;
    unsigned early_blocks;
    int early_bands, groups, group_bands;
    float scale_x, scale_y; // tap_scale(w, out_w) and tap_scale(h, out_h)
};

constexpr unsigned kRangeBit = 0x40000000u; // set in a value's bits iff |value| >= 2, infinite or NaN
constexpr unsigned kSignBit  = 0x80000000u; // set iff the value is negative or -0 (or a NaN with the sign bit)

constexpr int kWarps   = kStrip / kWarpSize;
constexpr int kBufCols = 32; // source columns per class in a warp's row buffer: four 32-byte sectors (eight chunks)

// Horizontal lerps of one buffered source row for all classes (taps at shared addresses tap0 / tap1 of class 0; one
// class is kBufCols floats further). Returns the OR of the results' bit patterns (see interp_row).
__device__ __forceinline__ unsigned interp_buffered(unsigned tap0, unsigned tap1, float lx, float (&out)[kClasses]) {
    unsigned bits = 0;
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        float const a = load_shared_float(tap0 + c * kBufCols * 4);
        float const b = load_shared_float(tap1 + c * kBufCols * 4);
        out[c]        = lerp(a, b, lx);
        bits |= __float_as_uint(out[c]);
    }
    return bits;
}

// One row of a band's per-warp row table: the output row's source rows y0 (y1 = min(y0 + 1, h - 1)) and vertical
// weight ly; an advance to this row also reads y1 and prefetches the bottom row of the next advance in this band (next,
// or -1). y0 = -1 ends the last run of rows.
struct __align__(16) RowEntry {
    int y0;
    int ly;
    int y1;
    int next;
};

// The output rows of one advance (the rows from e on while their y0 is the advance's y0): vertical lerps of the
// advance's top row and differences, then the per-pixel sequence (kFast: entropy_fast, for a warp whose values are
// all +0 or positive and below 2; otherwise entropy_compact). Every lane computes, so warp collectives see the full
// warp; only active lanes (real output columns) store, with evict-first stores (nothing reads them back here).
template <bool kFast>
__device__ __forceinline__ void run_rows(float const (&top)[kClasses], float const (&diff)[kClasses], int y0, int2& t,
                                         RowEntry const*& e, unsigned& pixel, unsigned out_w, bool active,
                                         uint8_t* __restrict__ labels, float* __restrict__ entropy) {
    do {
        float const ly = __int_as_float(t.y);
        float v[kClasses];
#pragma unroll
        for (int c = 0; c < kClasses; ++c)
            v[c] = __fmaf_rn(ly, diff[c], top[c]); // lerp(top[c], bottom[c], ly)
        int label;
        float ent;
        if constexpr (kFast) {
            PixelResult const res = entropy_fast(v);
            label                 = res.label;
            ent                   = res.entropy;
        } else {
            entropy_compact(v, label, ent);
        }
        if (active) {
            __stcs(labels + pixel, static_cast<uint8_t>(label));
            __stcs(entropy + pixel, ent);
        }
        pixel += out_w;
        ++e;
        t = make_int2(e->y0, e->ly);
    } while (t.x == y0);
}

// One thread per output column of a kStrip-column strip; each block walks the output rows of one band. The horizontal
// lerps of the top source row (y0) and the differences bottom - top stay in registers, so each vertical lerp
// lerp(top, bottom, ly) = fma(ly, bottom - top, top) is one FMA per class. The bottom row (y1) itself is parked in the
// warp's shared parking area (float4 per 4 classes, conflict-free): it becomes the next top row.
// Source rows: when upsampling vertically and a warp's taps of every class fit in kBufCols aligned columns (rows
// 32-byte aligned), the next advance's bottom row is copied into the warp's shared row buffer with cp.async as soon as
// the current one has been read, so its global latency overlaps the pixels in between; other rows are read directly.
template <int kPlane>
__global__ void __launch_bounds__(kStrip, kMinBlocks) columns_kernel(float const* __restrict__ low,
                                                                     uint8_t* __restrict__ labels,
                                                                     float* __restrict__ entropy, int h, int w,
                                                                     int out_h, int out_w, int strips, BandPlan plan) {
    // Per-warp row tables (each warp fills and reads its own, so the setup needs no block barrier).
    __shared__ RowEntry row_table_all[kWarps][kBandRows + kAlign + 1];
    // Per-warp parking area of the bottom row's horizontal lerps, [class / 4][lane] float4. During the band setup the
    // same 2560 bytes per warp hold the band's first top source row in the row-buffer layout [class][kBufCols].
    __shared__ __align__(16) float4 parked_all[kWarps][kClasses / 4][kWarpSize];
    __shared__ int2 column_coordinates[kStrip];
    __shared__ __align__(16) float row_buffer[kWarps][kClasses][kBufCols];
    bool const late  = blockIdx.x >= plan.early_blocks;
    unsigned const b = late ? blockIdx.x - plan.early_blocks : blockIdx.x;
    int const strip  = static_cast<int>(b % static_cast<unsigned>(strips));
    int band         = static_cast<int>(b / static_cast<unsigned>(strips));
    if (!late) {
        band = band % plan.groups * plan.group_bands + band / plan.groups;
        if (band >= plan.early_bands)
            return; // whole block, before any barrier
    }
    int const nominal     = late ? plan.split + band * plan.late_rows : band * plan.early_rows;
    int const nominal_end = min(nominal + (late ? plan.late_rows : plan.early_rows), late ? out_h : plan.split);
    int y_begin, y_end;
    band_boundaries(nominal, nominal_end, out_h, h, plan.scale_y, y_begin, y_end);
    int const rows = y_end - y_begin;

    int const lane    = static_cast<int>(threadIdx.x) % kWarpSize;
    int const warp    = static_cast<int>(threadIdx.x) / kWarpSize;
    int const x       = strip * kStrip + static_cast<int>(threadIdx.x);
    bool const active = x < out_w;
    int const plane   = h * w;
    // Warp row buffer: source columns [base, base + kBufCols) of every class. Taps are nondecreasing in x.
    unsigned tap0, tap1, copy_dst;
    int copy_src;
    int copy_size;
    bool buffered;
    int x0, x1;
    float lx;
    bool adjacent;
    unsigned const park   = static_cast<unsigned>(__cvta_generic_to_shared(&parked_all[warp][0][0]));
    unsigned const buffer = static_cast<unsigned>(__cvta_generic_to_shared(&row_buffer[warp][0][0]));
    {
        source_taps(active ? x : out_w - 1, w, plan.scale_x, x0, x1, lx);
        adjacent                 = __all_sync(kFullWarp, x1 == x0 + 1);
        unsigned const packed_x0 = static_cast<unsigned>(x0) | (adjacent ? 0u : 0x80000000u);
        store_column(column_coordinates + threadIdx.x, static_cast<int>(packed_x0), lx);
        int const base = __shfl_sync(kFullWarp, x0, 0) & ~7;               // 32-byte aligned (rows are, when w % 8 == 0)
        int const span = __shfl_sync(kFullWarp, x1, kWarpSize - 1) - base; // last needed column, relative to base
        buffered       = (w & 7) == 0 && span < kBufCols && h <= out_h;
        tap0           = buffer + 4u * static_cast<unsigned>(x0 - base);
        tap1           = buffer + 4u * static_cast<unsigned>(x1 - base);
        int const k = lane >> 3, j = lane & 7; // classes 5k .. 5k + 4; chunk j
        bool const need = 4 * j <= span;       // then base + 4j <= w - 4: the chunk lies in the row
        copy_size       = need ? 16 : 0;
        // Lane 8k + j copies chunk j of classes 5k through 5k + 4. Each quarter warp supplies a full
        // class window, with both halves of each 32-byte sector in one copy instruction.
        copy_dst = buffer + static_cast<unsigned>(4 * (5 * k * kBufCols + 4 * j));
        copy_src = (5 * k + 1) * plane + base + (need ? 4 * j : 0);
    }
    // The band's first top row (into the parking area) and first bottom row (into the row buffer) are both requested
    // now, so their latencies overlap each other and the row-table setup.
    int first_y0, first_y1;
    {
        float first_ly;
        source_taps(y_begin, h, plan.scale_y, first_y0, first_y1, first_ly);
    }
    int last_y0; // source row y0 of the band's last output row: a later advance exists while y0 < last_y0
    {
        int y1;
        float ly;
        source_taps(y_end - 1, h, plan.scale_y, last_y0, y1, ly);
    }
    RowEntry* const row_table = row_table_all[warp];
#pragma unroll
    for (int r = lane; r < kBandRows + kAlign + 1; r += kWarpSize) {
        if (r < rows) {
            int y0, y1;
            float ly;
            source_taps(y_begin + r, h, plan.scale_y, y0, y1, ly);
            // An advance to y0 prefetches the bottom row of the next advance in this band, y1 + 1 (clamped), if any.
            row_table[r] = RowEntry{y0, __float_as_int(ly), y1, y0 < last_y0 ? min(y1 + 1, h - 1) : -1};
        } else if (r == rows) {
            row_table[r] = RowEntry{-1, 0, 0, -1}; // ends the last run of rows
        }
    }

    float4* const bottom = &parked_all[warp][0][lane];
    unsigned top_bits    = 0, bottom_bits;
    {
        float r0[kClasses];
        if (buffered) {
            copy_async_five_class_chunks_l2_256b<kPlane>(copy_size, copy_dst, low + (copy_src + first_y0 * w), plane);
            __pipeline_commit();
            __pipeline_wait_prior(0);
            __syncwarp(); // every lane's copy has landed
            bottom_bits = interp_buffered(tap0, tap1, lx, r0);
            __syncwarp(); // every lane has read the buffer before it is refilled
            copy_async_five_class_chunks_l2_256b<kPlane>(copy_size, copy_dst, low + (copy_src + first_y1 * w), plane);
            __pipeline_commit();
        } else {
            bottom_bits = interp_row<kPlane>(low, plane, first_y0, w, x0, x1, lx, adjacent, r0);
        }
#pragma unroll
        for (int c = 0; c < kClasses; c += 4)
            bottom[c / 4 * kWarpSize] = make_float4(r0[c], r0[c + 1], r0[c + 2], r0[c + 3]);
    }
    __syncwarp(); // the warp's row table is complete

    float top[kClasses], diff[kClasses];
    int cur1 = first_y0;
    // Lanes past the right edge interpolated column out_w - 1 (clamped taps): they store that column's identical
    // results to it, so every store is unconditional.
    unsigned pixel = static_cast<unsigned>(y_begin) * static_cast<unsigned>(out_w) +
                     static_cast<unsigned>(active ? x : out_w - 1); // C * H * W < 2^31
    RowEntry const* e = row_table;
    int2 t            = make_int2(e->y0, e->ly);
    if (buffered) {
        // Vertical upsampling through the warp's row buffer (warp-uniform): every advance moves y0 one source row down,
        // onto the bottom row of the previous advance (parked; for the first advance the top row parked by the setup),
        // and its bottom row y1 is the row the previous advance (or the setup) copied into the buffer. Each advance
        // copies the bottom row of the next advance of this band (none after the last one: the copy is predicated off).
        while (t.x >= 0) {
            int const y0   = t.x;
            int const next = e->next; // bottom row of the next advance in this band, or -1
            float const cx = __int_as_float(load_column(column_coordinates + threadIdx.x).y);
            __pipeline_wait_prior(0);
            __syncwarp(); // the copy issued at the previous advance has landed for every lane
            top_bits = bottom_bits;
            float row[kClasses];
            bottom_bits = interp_buffered(tap0, tap1, cx, row);
            __syncwarp(); // every lane has read the buffer before it is refilled
            copy_async_five_class_chunks_l2_256b<kPlane>(copy_size, copy_dst, low + (copy_src + max(next, 0) * w), plane, next >= 0);
            __pipeline_commit();
#pragma unroll
            for (int c = 0; c < kClasses; c += 4) {
                float4 const s = bottom[c / 4 * kWarpSize];
                top[c]         = s.x;
                top[c + 1]     = s.y;
                top[c + 2]     = s.z;
                top[c + 3]     = s.w;
            }
#pragma unroll
            for (int c = 0; c < kClasses; c += 4)
                bottom[c / 4 * kWarpSize] = make_float4(row[c], row[c + 1], row[c + 2], row[c + 3]);
#pragma unroll
            for (int c = 0; c < kClasses; ++c)
                diff[c] = __fsub_rn(row[c], top[c]);
            if (__all_sync(kFullWarp, ((top_bits | bottom_bits) & (kRangeBit | kSignBit)) == 0))
                run_rows<true>(top, diff, y0, t, e, pixel, static_cast<unsigned>(out_w), active, labels, entropy);
            else
                run_rows<false>(top, diff, y0, t, e, pixel, static_cast<unsigned>(out_w), active, labels, entropy);
        }
        __pipeline_wait_prior(0); // no copy outlives the block
        return;
    }
    // General case (downsampling, unaligned rows or wide warp windows): one iteration per source row pair (advance),
    // then the run of output rows that share it.
    while (t.x >= 0) {
        int const y0      = t.x;
        int const y1      = e->y1;
        int2 const column = load_column(column_coordinates + threadIdx.x);
        float const cx    = __int_as_float(column.y);
        // The top row always comes from the parked slot: the previous bottom row (one-row advance) or a freshly
        // interpolated row parked first, so top has a single definition.
        if (y0 != cur1) {
            int const c0 = column.x & 0x7fffffff;
            float row[kClasses];
            bottom_bits = interp_row<kPlane>(low, plane, y0, w, c0, min(c0 + 1, w - 1), cx, column.x >= 0, row);
#pragma unroll
            for (int c = 0; c < kClasses; c += 4)
                bottom[c / 4 * kWarpSize] = make_float4(row[c], row[c + 1], row[c + 2], row[c + 3]);
        }
        top_bits = bottom_bits;
        float row[kClasses];
        {
            int const c0 = column.x & 0x7fffffff;
            bottom_bits  = interp_row<kPlane>(low, plane, y1, w, c0, min(c0 + 1, w - 1), cx, column.x >= 0, row);
        }
#pragma unroll
        for (int c = 0; c < kClasses; c += 4) {
            float4 const s = bottom[c / 4 * kWarpSize];
            top[c]         = s.x;
            top[c + 1]     = s.y;
            top[c + 2]     = s.z;
            top[c + 3]     = s.w;
        }
#pragma unroll
        for (int c = 0; c < kClasses; c += 4)
            bottom[c / 4 * kWarpSize] = make_float4(row[c], row[c + 1], row[c + 2], row[c + 3]);
#pragma unroll
        for (int c = 0; c < kClasses; ++c)
            diff[c] = __fsub_rn(row[c], top[c]);
        cur1 = y1;
        if (__all_sync(kFullWarp, ((top_bits | bottom_bits) & (kRangeBit | kSignBit)) == 0))
            run_rows<true>(top, diff, y0, t, e, pixel, static_cast<unsigned>(out_w), active, labels, entropy);
        else
            run_rows<false>(top, diff, y0, t, e, pixel, static_cast<unsigned>(out_w), active, labels, entropy);
    }
}

// Small or narrow outputs: one thread per output pixel, all four taps per class, categorical_entropy_pixel.
__global__ void __launch_bounds__(128) pixels_kernel(float const* __restrict__ low, uint8_t* __restrict__ labels,
                                                     float* __restrict__ entropy, int h, int w, int out_h, int out_w,
                                                     float scale_y, float scale_x) {
    int64_t const pixel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= static_cast<int64_t>(out_h) * out_w)
        return;
    int const y = static_cast<int>(pixel / out_w);
    int const x = static_cast<int>(pixel % out_w);
    int y0, y1, x0, x1;
    float ly, lx;
    source_taps(y, h, scale_y, y0, y1, ly);
    source_taps(x, w, scale_x, x0, x1, lx);
    int64_t const plane = static_cast<int64_t>(h) * w;
    float v[kClasses];
#pragma unroll
    for (int c = 0; c < kClasses; ++c) {
        float const* p     = low + c * plane;
        float const top    = lerp(__ldg(p + static_cast<int64_t>(y0) * w + x0), __ldg(p + static_cast<int64_t>(y0) * w + x1), lx);
        float const bottom = lerp(__ldg(p + static_cast<int64_t>(y1) * w + x0), __ldg(p + static_cast<int64_t>(y1) * w + x1), lx);
        v[c]               = lerp(top, bottom, ly);
    }
    entropy[pixel] = categorical_entropy_pixel<true>([&](int c) { return v[c]; }, labels + pixel);
}

// Resident columns_kernel blocks on the current device: SM count x occupancy.
int column_slots(int device) {
    int per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, columns_kernel<0>, kStrip, 0));
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms * std::max(per_sm, 1);
}

// low FP32 [20,h,w] -> labels UINT8 and entropy FP32 [out_h,out_w] on stream, as upsample_logits_kernel followed by
// categorical_entropy_kernel<true>, bit for bit, without the frame-size logits.
void upsample_entropy(float const* low, uint8_t* lab, float* ent, int h, int w, int out_h, int out_w, int dev,
                      cudaStream_t stream) {
    int64_t const pixels = static_cast<int64_t>(out_h) * out_w;
    // out_w <= INT32_MAX - kStrip (checked by the callers): column indices up to strips * kStrip fit in int, and the
    // block counts below stay under pixels / (kStrip / 2) + out_h.
    int const strips = static_cast<int>((static_cast<int64_t>(out_w) + kStrip - 1) / kStrip);
    int const slots  = column_slots(dev);
    if (out_w < kStrip / 2 || pixels < static_cast<int64_t>(kStrip) * slots) {
        // Narrow or small output: one thread per pixel (one-warp blocks spread a small grid over more SMs).
        int const threads = pixels < static_cast<int64_t>(kStrip) * slots ? kWarpSize : 128;
        pixels_kernel<<<static_cast<unsigned>((pixels + threads - 1) / threads), threads, 0, stream>>>(
            low, lab, ent, h, w, out_h, out_w, tap_scale(h, out_h), tap_scale(w, out_w));
        return;
    }
    // Band scheduling (tuned at the production output size on Ampere; the launch geometry is part of the measured
    // timings): bands of kBandRows output rows, fewer when that would leave fewer than kBlocksPerSlot blocks per
    // resident slot; the last ~kLateWavesTimes2 / 2 waves of blocks get bands of 1 / kLateRowsDivisor of those rows.
    constexpr int64_t kBlocksPerSlot = 10, kLateRowsDivisor = 5, kLateWavesTimes2 = 3;
    int64_t rows = static_cast<int64_t>(strips) * out_h / (kBlocksPerSlot * static_cast<int64_t>(slots));
    rows         = rows > kBandRows ? kBandRows : rows < 1 ? 1
                                                           : rows;
    BandPlan plan;
    plan.scale_x    = tap_scale(w, out_w);
    plan.scale_y    = tap_scale(h, out_h);
    plan.early_rows = static_cast<int>(rows);
    plan.late_rows  = static_cast<int>(rows > kLateRowsDivisor ? rows / kLateRowsDivisor : 1);
    int64_t late    = (kLateWavesTimes2 * static_cast<int64_t>(slots) * plan.late_rows + 2 * strips - 1) / (2 * strips);
    late            = late / plan.late_rows * plan.late_rows;
    if (late > out_h / 4)
        late = 0;
    plan.split            = out_h - static_cast<int>(late);
    int const early_bands = (plan.split + plan.early_rows - 1) / plan.early_rows;
    int const late_bands  = static_cast<int>((late + plan.late_rows - 1) / plan.late_rows);
    // About 5/6 of a wave of blocks between consecutive bands of a group: a band starts shortly before the band above
    // it finishes, so the source rows they share are still in L2 for the second read (fewer L2 misses than a spacing
    // of one full wave).
    int groups            = (5 * slots + 3 * strips) / (6 * strips);
    groups                = groups < 1 ? 1 : groups > early_bands ? early_bands
                                                                  : groups;
    plan.early_bands      = early_bands;
    plan.groups           = groups;
    plan.group_bands      = (early_bands + groups - 1) / groups;
    plan.early_blocks     = static_cast<unsigned>(strips) * static_cast<unsigned>(groups * plan.group_bands);
    unsigned const blocks = plan.early_blocks + static_cast<unsigned>(strips) * static_cast<unsigned>(late_bands);
    // The engine's static resize input (1024 x 2048) is the one plane size with a compile-time class stride.
    if (static_cast<int64_t>(h) * w == kProductionPlane)
        columns_kernel<kProductionPlane><<<blocks, kStrip, 0, stream>>>(low, lab, ent, h, w, out_h, out_w, strips, plan);
    else
        columns_kernel<0><<<blocks, kStrip, 0, stream>>>(low, lab, ent, h, w, out_h, out_w, strips, plan);
}
} // namespace

namespace {
// Contiguous CUDA FP32 [20,h,w] low-resolution logits, inference only; class planes use 32-bit offsets.
void check_lowres(at::Tensor const& lowres) {
    TORCH_CHECK(lowres.is_cuda() && lowres.scalar_type() == at::kFloat && lowres.dim() == 3 && lowres.size(0) == kClasses &&
                    lowres.size(1) > 0 && lowres.size(2) > 0 && lowres.is_contiguous() &&
                    lowres.numel() <= std::numeric_limits<int32_t>::max(),
                "low-resolution logits require contiguous CUDA FP32 [20,h,w] below 2^31 elements");
    TORCH_CHECK(!lowres.requires_grad(), "low-resolution logits support inference only");
}
} // namespace

// Contiguous CUDA FP32 [20,h,w] -> preallocated FP32 [20,H,W] by TensorRT's LINEAR / HALF_PIXEL formula, explicitly
// rounded (arch-independent); equal to TensorRT's resize before Blackwell.
void upsample_logits_out(at::Tensor const& lowres, at::Tensor const& output) {
    check_lowres(lowres);
    TORCH_CHECK(output.device() == lowres.device() && output.scalar_type() == at::kFloat && output.dim() == 3 &&
                    output.size(0) == kClasses && output.size(1) > 0 && output.size(2) > 0 && output.is_contiguous(),
                "invalid upsampled logits output");
    c10::cuda::CUDAGuard guard(lowres.device());
    auto stream          = at::cuda::getCurrentCUDAStream(lowres.get_device());
    int64_t const values = output.numel();
    upsample_logits_kernel<<<(values + 255) / 256, 256, 0, stream>>>(
        lowres.const_data_ptr<float>(), output.mutable_data_ptr<float>(), static_cast<int>(lowres.size(1)),
        static_cast<int>(lowres.size(2)), static_cast<int>(output.size(1)), static_cast<int>(output.size(2)),
        tap_scale(static_cast<int>(lowres.size(1)), static_cast<int>(output.size(1))),
        tap_scale(static_cast<int>(lowres.size(2)), static_cast<int>(output.size(2))));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Bit for bit mask2former_postprocess_out(upsample_logits_out(lowres) at the outputs' [H,W] size, no predictions, no
// logits update), without the frame-size logits: write entropy FP32, labels uint8 and mask bool [H,W] on the current
// stream. lowres must be 256-byte aligned.
void mask2former_postprocess_lowres_out(at::Tensor const& lowres, int64_t building_id, at::Tensor const& entropy,
                                        at::Tensor const& labels, at::Tensor const& mask) {
    constexpr int kMinVectorizedPixels = 128;
    check_lowres(lowres);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(lowres.const_data_ptr()) % 256 == 0,
                "low-resolution logits must be 256-byte aligned");
    TORCH_CHECK(entropy.device() == lowres.device() && entropy.scalar_type() == at::kFloat && entropy.dim() == 2 &&
                    entropy.is_contiguous(),
                "invalid entropy output");
    auto const pixels = entropy.numel();
    TORCH_CHECK(pixels >= kMinVectorizedPixels && pixels % kReductionWidth == 0 &&
                    pixels <= std::numeric_limits<int32_t>::max() &&
                    entropy.size(1) <= std::numeric_limits<int32_t>::max() - kStrip,
                "entropy requires a vectorized spatial reduction below 2^31 pixels and a width below 2^31 - 128");
    TORCH_CHECK(building_id >= 0 && building_id < kClasses, "invalid building class");
    TORCH_CHECK(labels.device() == lowres.device() && labels.scalar_type() == at::kByte && labels.is_contiguous() &&
                    labels.sizes() == entropy.sizes(),
                "invalid labels output");
    TORCH_CHECK(mask.device() == lowres.device() && mask.scalar_type() == at::kBool && mask.is_contiguous() &&
                    mask.sizes() == entropy.sizes(),
                "invalid mask output");
    c10::cuda::CUDAGuard guard(lowres.device());
    upsample_entropy(lowres.const_data_ptr<float>(), labels.mutable_data_ptr<uint8_t>(), entropy.mutable_data_ptr<float>(),
                     static_cast<int>(lowres.size(1)), static_cast<int>(lowres.size(2)), static_cast<int>(entropy.size(0)),
                     static_cast<int>(entropy.size(1)), lowres.get_device(),
                     at::cuda::getCurrentCUDAStream(lowres.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Predictions alias labels; each filter thread reads its pixel before writing it.
    filter_uncertain(nullptr, labels, building_id, entropy, labels, mask);
}
