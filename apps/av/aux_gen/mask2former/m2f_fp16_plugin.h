// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "apps/av/aux_gen/mask2former/m2f_backbone_plugin.h"
#include <array>
#include <new>

namespace m2f_fp16 {
using namespace nvinfer1;
using namespace backbone_fusions;
constexpr int kHidden = 2736;

// Stateless serialization: weights are ordinary engine-owned tensor inputs.
// Derived classes supply fixed tensor contracts and enqueue on the caller's stream.
template <class Derived, int Inputs>
class HalfPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fields_{0, nullptr};

protected:
    bool ready_ = false;
    bool valid(PluginTensorDesc const* in, PluginTensorDesc const* out) const noexcept {
        std::array<Dims, Inputs> dims;
        for (int i = 0; i < Inputs; ++i) {
            if (!half_linear(in[i]))
                return false;
            dims[i] = in[i].dims;
        }
        if (!Derived::validShapes(dims) || !half_linear(out[0]))
            return false;
        auto expected = dims[0];
        if (Derived::kChannels)
            expected.d[expected.nbDims - 1] = Derived::kChannels;
        if (out[0].dims.nbDims != expected.nbDims)
            return false;
        for (int i = 0; i < expected.nbDims; ++i)
            if (out[0].dims.d[i] != expected.d[i])
                return false;
        return true;
    }

public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        switch (t) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override {
        auto* result = new (std::nothrow) Derived();
        // TensorRT may clone an already configured runtime instance. Preserve its
        // readiness, but never copy cached GEMM pointers into another context.
        if (result)
            result->ready_ = ready_;
        return result;
    }
    char const* getPluginName() const noexcept override { return Derived::kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return "nre"; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != Inputs)
            return 1;
        for (int i = 0; i < ni; ++i)
            if (in[i] != DataType::kHALF)
                return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (ni != Inputs || ns || no != 1 || in[0].nbDims != 3)
            return 1;
        out[0] = in[0];
        if (Derived::kChannels)
            out[0].d[2] = b.constant(Derived::kChannels);
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return ni == Inputs && no == 1 && p >= 0 && p <= Inputs && half_linear(io[p].desc);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (ni != Inputs || no != 1)
            return 1;
        std::array<Dims, Inputs> lo, hi;
        for (int i = 0; i < Inputs; ++i) {
            lo[i] = in[i].min;
            hi[i] = in[i].max;
        }
        return Derived::validShapes(lo) && Derived::validShapes(hi) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni, PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != Inputs || no != 1 || !valid(in, out))
            return 1;
        int device = 0;
        cudaDeviceProp properties{};
        // The GEMMs use SM80 instructions; embedded PTX supports newer devices.
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess || properties.major < 8)
            return 1;
        ready_ = true;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* x, void* const* y, void*, cudaStream_t stream) noexcept override {
        if (!ready_ || !valid(in, out) || !y[0])
            return 1;
        for (int i = 0; i < Inputs; ++i)
            if (!x[i])
                return 1;
        return static_cast<Derived*>(this)->run(in, x, y[0], stream);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};

template <class Plugin>
class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0, nullptr};

public:
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* f, TensorRTPhase) noexcept override {
        return f && f->nbFields ? nullptr : new (std::nothrow) Plugin();
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    char const* getPluginName() const noexcept override { return Plugin::kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return "nre"; }
};
} // namespace m2f_fp16
