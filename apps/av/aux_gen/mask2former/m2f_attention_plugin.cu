// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Packed FP16 QKV[B,S,3072] -> output[B,S,1024], 16 heads of width 64.
// External attention implementation; native TensorRT fallback is selected at engine level.
#include "apps/av/aux_gen/mask2former/m2f_attention_backend.h"
#include "apps/av/aux_gen/mask2former/m2f_backbone_plugin.h"
#include <NvInferRuntime.h>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <new>
using namespace nvinfer1;
using namespace backbone_fusions;
namespace {
constexpr int C       = kEmbedding;
constexpr char NAME[] = "M2F_Attention_FP16";
size_t workspace(int b, int s) {
    return size_t(b) * s * kHeads * sizeof(float);
}
bool valid(Dims const& d) {
    return valid_activation(d, 3 * C);
}
class Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fields_{0, nullptr};
    cudaDeviceProp device_{};
    bool device_ready_                 = false;
    bool initialization_attempted_     = false;
    void* library_                     = nullptr;
    AttentionBackendV1 const* backend_ = nullptr;

public:
    ~Plugin() override {
        if (library_)
            dlclose(library_);
    }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        switch (t) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        default: return nullptr;
        }
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Plugin(); }
    char const* getPluginName() const noexcept override { return NAME; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return ni == 1 && no == 1 && valid(in[0].min) && valid(in[0].max) ? 0 : 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (ni != 1 || no != 1 || in[0] != DataType::kHALF)
            return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (ni != 1 || no != 1 || ns || in[0].nbDims != 3)
            return 1;
        out[0]      = in[0];
        out[0].d[2] = b.constant(C);
        return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return ni == 1 && no == 1 && pos >= 0 && pos < 2 && io[pos].desc.type == DataType::kHALF && io[pos].desc.format == TensorFormat::kLINEAR;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) const noexcept override {
        return ni == 1 && no == 1 && valid(in[0].max) ? workspace(in[0].max.d[0], in[0].max.d[1]) : 0;
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni, PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != 1 || no != 1 || !valid(in[0].dims) || !half_linear(in[0]) || !valid_output(out[0], in[0].dims, C))
            return 1;
        if (!device_ready_) {
            if (initialization_attempted_)
                return 1;
            initialization_attempted_ = true;
            int device                = 0;
            cudaDeviceProp properties{};
            if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess || !supported_device(properties))
                return 1;
            device_          = properties;
            char const* path = std::getenv("NUREC_ATTENTION_LIBRARY");
            library_         = dlopen(path ? path : "libm2f_fa3.so", RTLD_NOW | RTLD_LOCAL);
            if (library_) {
                auto get       = reinterpret_cast<GetAttentionBackendV1>(dlsym(library_, "nurec_m2f_attention_backend_v1"));
                auto candidate = get ? get() : nullptr;
                if (candidate && candidate->struct_size == sizeof(AttentionBackendV1) && candidate->supports &&
                    candidate->workspace_size && candidate->enqueue && candidate->supports(properties.major * 10 + properties.minor) &&
                    candidate->workspace_size(kMaxBatch, kMaxSequence) <= workspace(kMaxBatch, kMaxSequence) &&
                    candidate->workspace_size(in[0].dims.d[0], in[0].dims.d[1]) <= workspace(in[0].dims.d[0], in[0].dims.d[1]))
                    backend_ = candidate;
            }
            if (!backend_) {
                std::fprintf(stderr, "Requested FA3 backend is unavailable or incompatible\n");
                return 1;
            }
            std::fprintf(stderr, "Mask2Former attention backend: fa3\n");
            device_ready_ = true;
        }
        return backend_ && backend_->workspace_size(in[0].dims.d[0], in[0].dims.d[1]) > workspace(in[0].dims.d[0], in[0].dims.d[1]) ? 1 : 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* x, void* const* y, void* work, cudaStream_t stream) noexcept override {
        if (!device_ready_ || !valid(in[0].dims) || !half_linear(in[0]) || !valid_output(out[0], in[0].dims, C) || !x[0] || !y[0] || !work)
            return 1;
        int b = in[0].dims.d[0], s = in[0].dims.d[1];
        if (backend_) {
            if (backend_->workspace_size(b, s) > workspace(b, s))
                return 1;
            return backend_->enqueue(x[0], y[0], work, b, s, device_.major * 10 + device_.minor, device_.multiProcessorCount, stream);
        }
        return 1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};
class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0, nullptr};

public:
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* f, TensorRTPhase) noexcept override {
        if (f && f->nbFields)
            return nullptr;
        return new (std::nothrow) Plugin();
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    char const* getPluginName() const noexcept override { return NAME; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
Creator creator;
} // namespace
extern "C" __attribute__((visibility("default"))) IPluginCreatorInterface* const* getCreators(int32_t& n) {
    static IPluginCreatorInterface* list[] = {&creator};
    n                                      = 1;
    return list;
}
extern "C" __attribute__((visibility("default"))) void setLoggerFinder(ILoggerFinder*) {}
