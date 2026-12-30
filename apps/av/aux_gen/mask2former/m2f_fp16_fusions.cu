// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SM80+ inference fusions with FP32 matrix accumulation.
#include "apps/av/aux_gen/mask2former/m2f_fp16_plugin.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include <cstdint>
#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <device/dual_gemm.h>
#include <thread/left_silu_and_mul.h>
#include <type_traits>
#include <utility>

namespace m2f_fp16 {
// ARM native TensorRT rounds after SiLU and FC2 LayerScale, so the fused plugins preserve those boundaries on ARM.
#if defined(__aarch64__)
constexpr bool kRoundArmIntermediates = true;
#else
constexpr bool kRoundArmIntermediates = false;
#endif

namespace swiglu {
using H         = cutlass::half_t;
using Epi       = cutlass::epilogue::thread::LinearCombination<H, 8, float, float, cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
using FusedGate = cutlass::epilogue::thread::LeftSiLUAndMul<H, 8, H, float>;

// ARM native TensorRT stores SiLU in Half before multiplying by the other branch.
struct RoundedGate : FusedGate {
    using FusedGate::FusedGate;
    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const& lhs, FragmentAccumulator const& rhs) const {
        FragmentOutput result;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i)
            result[i] = (*this)(lhs[i], rhs[i]);
        return result;
    }
    CUTLASS_DEVICE H operator()(H const& lhs, H const& rhs) const {
        cutlass::epilogue::thread::SiLu<float> silu;
        H activated(silu(float(lhs)));
        return H(float(activated) * float(rhs));
    }
};
using Gate = std::conditional_t<kRoundArmIntermediates, RoundedGate, FusedGate>;
using Dual = cutlass::gemm::device::DualGemm<H, cutlass::layout::RowMajor, H, cutlass::layout::RowMajor, cutlass::layout::RowMajor, H, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<32, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>, Epi, Epi, Gate, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 4, false, false, false>;

// X[B,S,1024], W[2,1024,2736], bias[2,2736] -> Y[B,S,2736].
class SwiGLU final : public HalfPlugin<SwiGLU, 3> {
public:
    static constexpr char kName[]  = "M2fSwiGLU";
    static constexpr int kChannels = kHidden;
    static bool validShapes(std::array<Dims, 3> const& d) {
        return valid_activation(d[0], kEmbedding) && d[1].nbDims == 3 && d[1].d[0] == 2 && d[1].d[1] == kEmbedding && d[1].d[2] == kHidden && d[2].nbDims == 2 && d[2].d[0] == 2 && d[2].d[1] == kHidden;
    }
    int run(PluginTensorDesc const* in, void const* const* x, void* y, cudaStream_t stream) noexcept {
        int m = in[0].dims.d[0] * in[0].dims.d[1], n = kHidden, k = kEmbedding;
        auto w = static_cast<H const*>(x[1]);
        auto b = static_cast<H const*>(x[2]);
        Dual::Arguments args(cutlass::gemm::DualGemmMode::kGemm, {m, n, k}, {static_cast<H const*>(x[0]), k}, {w, n}, {b, 0}, {nullptr, n}, {w + n * k, n}, {b + n, 0}, {nullptr, n}, {static_cast<H*>(y), n}, {1.f, 1.f}, {1.f, 1.f}, {});
        Dual op;
        if (op.can_implement(args) != cutlass::Status::kSuccess || op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess || op.run(stream) != cutlass::Status::kSuccess)
            return 1;
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};
} // namespace swiglu
namespace linear {
using H = cutlass::half_t;
template <class T>
struct Identity {
    CUTLASS_HOST_DEVICE T operator()(T const& x) const { return x; }
};
template <bool Separate, class T>
struct HalfFinal;
template <bool Separate, int Count>
struct HalfFinal<Separate, cutlass::Array<H, Count>> {
    CUTLASS_DEVICE cutlass::Array<H, Count> operator()(cutlass::Array<H, Count> const& a, cutlass::Array<H, Count> const& b, cutlass::Array<H, Count> const& c) const {
        cutlass::Array<H, Count> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Count; i++) {
            H av = a[i], bv = b[i], cv = c[i];
            if constexpr (Separate)
                out[i] = H(__hadd_rn(__hmul_rn(av.to_half(), bv.to_half()), cv.to_half()));
            else
                out[i] = H(__hfma(av.to_half(), bv.to_half(), cv.to_half()));
        }
        return out;
    }
};
template <class Kernel>
struct Sm8Kernel : Kernel {
    template <class... Args>
    CUTLASS_DEVICE static void invoke(Args&&... args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        Kernel::invoke(std::forward<Args>(args)...);
#endif
    }
};
template <bool Separate>
struct Definition {
    using Block    = cutlass::gemm::GemmShape<192, 128, 32>;
    using Warp     = cutlass::gemm::GemmShape<48, 64, 32>;
    using Map      = cutlass::epilogue::threadblock::OutputTileThreadLayout<Block, Warp, H, 8, 1>;
    using Acc      = cutlass::epilogue::threadblock::VisitorAccFetch;
    using Bias     = cutlass::epilogue::threadblock::VisitorRowBroadcast<Map, H, cute::Stride<cute::_0, cute::_1, int64_t>>;
    using AddBias  = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Biased   = cutlass::epilogue::threadblock::Sm80EVT<AddBias, Acc, Bias>;
    using Round    = cutlass::epilogue::threadblock::VisitorCompute<Identity, H, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Rounded  = cutlass::epilogue::threadblock::Sm80EVT<Round, Biased>;
    using Gamma    = Bias;
    using Residual = cutlass::epilogue::threadblock::VisitorAuxLoad<Map, H, cute::Stride<int64_t, cute::_1, int64_t>>;
    template <class T>
    using Final       = HalfFinal<Separate, T>;
    using Fma         = cutlass::epilogue::threadblock::VisitorCompute<Final, H, H, cutlass::FloatRoundStyle::round_to_nearest>;
    using Scaled      = cutlass::epilogue::threadblock::Sm80EVT<Fma, Rounded, Gamma, Residual>;
    using Store       = cutlass::epilogue::threadblock::VisitorAuxStore<Map, H, cutlass::FloatRoundStyle::round_to_nearest, cute::Stride<int64_t, cute::_1, int64_t>>;
    using Output      = cutlass::epilogue::threadblock::Sm80EVT<Store, Scaled>;
    using Accumulator = float;
    using Kernel      = Sm8Kernel<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        H, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
        H, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
        H, cutlass::layout::RowMajor, 8, Accumulator, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        Block, Warp, cutlass::gemm::GemmShape<16, 8, 16>, Output,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 3, cutlass::arch::OpMultiplyAdd, 1>::GemmKernel>;
    using Gemm        = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// X[B,S,K], residual[B,S,1024], W[1024,K], bias/gamma[1024] -> Half Y[B,S,1024].
// On ARM, FC2 rounds the scaled projection to Half before residual addition.
class LinearResidual final : public HalfPlugin<LinearResidual, 5> {
    Definition<false>::Gemm projection_;
    Definition<true>::Gemm fc2_;
    std::array<void const*, 6> pointers_{};
    int rows_  = 0;
    int width_ = 0;

    template <bool Separate>
    int launch(typename Definition<Separate>::Gemm& operation, PluginTensorDesc const* in, void const* const* x, void* y, cudaStream_t stream) noexcept {
        using D        = Definition<Separate>;
        using Gemm     = typename D::Gemm;
        using Bias     = typename D::Bias;
        using Gamma    = typename D::Gamma;
        using Residual = typename D::Residual;
        using Store    = typename D::Store;
        using Output   = typename D::Output;
        int m = in[0].dims.d[0] * in[0].dims.d[1], n = kEmbedding, k = in[0].dims.d[2];
        std::array<void const*, 6> key{x[0], x[1], x[2], x[3], x[4], y};
        if (rows_ != m || width_ != k || pointers_ != key) {
            typename Bias::Arguments b{static_cast<H const*>(x[3]), H(0), {cute::_0{}, cute::_1{}, n}};
            typename Gamma::Arguments g{static_cast<H const*>(x[4]), H(1), {cute::_0{}, cute::_1{}, n}};
            typename Residual::Arguments r{static_cast<H*>(const_cast<void*>(x[1])), H(0), {n, cute::_1{}, int64_t(m) * n}};
            typename Store::Arguments store{static_cast<H*>(y), {n, cute::_1{}, int64_t(m) * n}};
            typename Output::Arguments callbacks{{{{{}, b, {}}, {}}, g, r, {}}, store};
            typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, callbacks, static_cast<H const*>(x[0]), static_cast<H const*>(x[2]), nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
            if (Gemm::get_workspace_size(args) || operation.can_implement(args) != cutlass::Status::kSuccess || operation.initialize(args, nullptr, stream) != cutlass::Status::kSuccess)
                return 1;
            rows_     = m;
            width_    = k;
            pointers_ = key;
        }
        return operation.run(stream) == cutlass::Status::kSuccess && cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

public:
    static constexpr char kName[]  = "M2fLinearResidual";
    static constexpr int kChannels = kEmbedding;
    static bool validShapes(std::array<Dims, 5> const& d) {
        int k = d[0].nbDims == 3 ? d[0].d[2] : 0;
        return (k == kHidden || k == kEmbedding) && valid_activation(d[0], k) && valid_activation(d[1], kEmbedding) && d[0].d[0] == d[1].d[0] && d[0].d[1] == d[1].d[1] && d[2].nbDims == 2 && d[2].d[0] == kEmbedding && d[2].d[1] == k && d[3].nbDims == 1 && d[3].d[0] == kEmbedding && d[4].nbDims == 1 && d[4].d[0] == kEmbedding;
    }
    int run(PluginTensorDesc const* in, void const* const* x, void* y, cudaStream_t stream) noexcept {
        if constexpr (kRoundArmIntermediates) {
            if (in[0].dims.d[2] == kHidden)
                return launch<true>(fc2_, in, x, y, stream);
        }
        return launch<false>(projection_, in, x, y, stream);
    }
};
} // namespace linear

// Binary Half mask[1,100,L] -> unchanged rows except fully masked rows become zero.
// The graph rewrite proves inputs contain only exact 0/1 values. The opaque
// boundary prevents native fusion from recreating eight independent head masks.
template <class Vec>
__global__ void clearRows(__half const* x, __half* y, int length) {
    int row         = blockIdx.x;
    auto row_mask   = x + int64_t(row) * length;
    bool all_masked = true;
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        if ((__half_as_ushort(row_mask[i]) & 0x7fff) == 0) {
            all_masked = false;
            break;
        }
    }
    // Keep the reduction with the row write. TensorRT 10.13 cannot compile
    // this tiled reduce in the composed same-SM decoder graph.
    bool clear = __syncthreads_and(all_masked);
    auto in    = reinterpret_cast<Vec const*>(row_mask);
    auto out   = reinterpret_cast<Vec*>(y + int64_t(row) * length);
    for (int i = threadIdx.x; i < length * 2 / int(sizeof(Vec)); i += blockDim.x)
        out[i] = clear ? Vec{} : in[i];
}

class SharedMaskRows final : public HalfPlugin<SharedMaskRows, 1> {
public:
    static constexpr char kName[]  = "M2fClearFullMaskRows";
    static constexpr int kChannels = 0;
    static bool validShapes(std::array<Dims, 1> const& d) {
        return d[0].nbDims == 3 && d[0].d[0] == 1 && d[0].d[1] == 100 && d[0].d[2] > 0 && d[0].d[2] <= 43808;
    }
    int run(PluginTensorDesc const* in, void const* const* x, void* y, cudaStream_t stream) noexcept {
        int length          = in[0].dims.d[2];
        auto mask           = static_cast<__half const*>(x[0]);
        auto output         = static_cast<__half*>(y);
        uintptr_t alignment = reinterpret_cast<uintptr_t>(mask) | reinterpret_cast<uintptr_t>(output) | uintptr_t(length) * 2;
        if (!(alignment & 15))
            clearRows<uint4><<<100, 256, 0, stream>>>(mask, output, length);
        else if (!(alignment & 7))
            clearRows<uint64_t><<<100, 256, 0, stream>>>(mask, output, length);
        else if (!(alignment & 3))
            clearRows<uint32_t><<<100, 256, 0, stream>>>(mask, output, length);
        else
            clearRows<uint16_t><<<100, 256, 0, stream>>>(mask, output, length);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};
} // namespace m2f_fp16
extern "C" __attribute__((visibility("default"))) nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& n) {
    static m2f_fp16::Creator<m2f_fp16::swiglu::SwiGLU> swiglu;
    static m2f_fp16::Creator<m2f_fp16::linear::LinearResidual> linear;
    static m2f_fp16::Creator<m2f_fp16::SharedMaskRows> mask;
    static nvinfer1::IPluginCreatorInterface* creators[]{&swiglu, &linear, &mask};
    n = 3;
    return creators;
}
extern "C" __attribute__((visibility("default"))) void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
