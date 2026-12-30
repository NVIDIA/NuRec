// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Replaces the fp16 enqueue of TensorRT's built-in MultiscaleDeformableAttnPlugin_TRT version "1" with a faster
// im2col kernel. The built-in creator is kept: every plugin instance wraps a built-in instance and forwards to it,
// so shapes, formats and serialization are unchanged, and inputs outside the fast path run the built-in kernel.

#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <string>

#include "apps/av/aux_gen/mask2former/msda_im2col_fp16.h"

namespace {
using namespace nvinfer1;

char const* const kName    = "MultiscaleDeformableAttnPlugin_TRT";
char const* const kVersion = "1";

// Compute capabilities on which the fast kernel was validated against the built-in kernel.
bool fastArch() {
    int32_t device = 0;
    int32_t major  = 0;
    int32_t minor  = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return false;
    }
    int32_t const cc = major * 10 + minor;
    return cc == 86 || cc == 89 || cc == 90 || cc == 100;
}

template <typename T>
bool aligned16(T const* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

class MsdaPlugin final : public IPluginV2DynamicExt {
public:
    explicit MsdaPlugin(IPluginV2DynamicExt* inner)
        : mInner(inner)
        , mFastArch(fastArch()) {
    }

    IPluginV2DynamicExt* clone() const noexcept override {
        auto* inner = mInner->clone();
        if (inner == nullptr) {
            return nullptr;
        }
        auto* p = new (std::nothrow) MsdaPlugin(inner);
        if (p == nullptr) {
            inner->destroy();
            return nullptr;
        }
        return p;
    }

    DimsExprs getOutputDimensions(
        int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept override {
        return mInner->getOutputDimensions(outputIndex, inputs, nbInputs, exprBuilder);
    }

    bool supportsFormatCombination(
        int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override {
        return mInner->supportsFormatCombination(pos, inOut, nbInputs, nbOutputs);
    }

    void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out,
                         int32_t nbOutputs) noexcept override {
        mInner->configurePlugin(in, nbInputs, out, nbOutputs);
    }

    size_t getWorkspaceSize(PluginTensorDesc const* inputs, int32_t nbInputs, PluginTensorDesc const* outputs,
                            int32_t nbOutputs) const noexcept override {
        return mInner->getWorkspaceSize(inputs, nbInputs, outputs, nbOutputs);
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
                    void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        Dims const& v   = inputDesc[0].dims;
        Dims const& loc = inputDesc[3].dims;
        // The built-in kernel indexes value and output in int32; larger inputs stay on it.
        int64_t const pixelChannels = int64_t{msda::kHeads} * msda::kChannels;
        bool const inRange          = v.d[0] * v.d[1] * pixelChannels <= std::numeric_limits<int32_t>::max() && v.d[0] * loc.d[1] * pixelChannels <= std::numeric_limits<int32_t>::max();
        bool const fast             = mFastArch && inputDesc[0].type == DataType::kHALF && v.d[2] == msda::kHeads && v.d[3] == msda::kChannels && inputDesc[1].dims.d[0] == msda::kLevels && loc.d[4] == msda::kPoints && inRange && aligned16(inputs[0]) && aligned16(inputs[3]) && aligned16(outputs[0]);
        if (!fast) {
            return mInner->enqueue(inputDesc, outputDesc, inputs, outputs, workspace, stream);
        }
        return msda_im2col_fp16_forward(stream, static_cast<__half const*>(inputs[0]),
                                        static_cast<int32_t const*>(inputs[1]), static_cast<int32_t const*>(inputs[2]),
                                        static_cast<__half const*>(inputs[3]), static_cast<__half const*>(inputs[4]),
                                        static_cast<__half*>(outputs[0]), static_cast<int32_t>(v.d[0]),
                                        static_cast<int32_t>(v.d[1]), static_cast<int32_t>(loc.d[1]));
    }

    DataType getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept override {
        return mInner->getOutputDataType(index, inputTypes, nbInputs);
    }

    void attachToContext(cudnnContext* cudnn, cublasContext* cublas, IGpuAllocator* allocator) noexcept override {
        mInner->attachToContext(cudnn, cublas, allocator);
    }

    void detachFromContext() noexcept override {
        mInner->detachFromContext();
    }

    char const* getPluginType() const noexcept override {
        return mInner->getPluginType();
    }

    char const* getPluginVersion() const noexcept override {
        return mInner->getPluginVersion();
    }

    int32_t getNbOutputs() const noexcept override {
        return mInner->getNbOutputs();
    }

    int32_t initialize() noexcept override {
        return mInner->initialize();
    }

    void terminate() noexcept override {
        mInner->terminate();
    }

    size_t getSerializationSize() const noexcept override {
        return mInner->getSerializationSize();
    }

    void serialize(void* buffer) const noexcept override {
        mInner->serialize(buffer);
    }

    void destroy() noexcept override {
        mInner->destroy();
        delete this;
    }

    void setPluginNamespace(char const* ns) noexcept override {
        mInner->setPluginNamespace(ns);
    }

    char const* getPluginNamespace() const noexcept override {
        return mInner->getPluginNamespace();
    }

private:
    IPluginV2DynamicExt* mInner;
    bool mFastArch;
};

class MsdaCreator final : public IPluginCreator {
public:
    explicit MsdaCreator(IPluginCreator* builtin)
        : mBuiltin(builtin) {
    }

    char const* getPluginName() const noexcept override {
        return mBuiltin->getPluginName();
    }

    char const* getPluginVersion() const noexcept override {
        return mBuiltin->getPluginVersion();
    }

    PluginFieldCollection const* getFieldNames() noexcept override {
        return mBuiltin->getFieldNames();
    }

    IPluginV2* createPlugin(char const* name, PluginFieldCollection const* fc) noexcept override {
        return wrap(mBuiltin->createPlugin(name, fc));
    }

    IPluginV2* deserializePlugin(char const* name, void const* data, size_t length) noexcept override {
        return wrap(mBuiltin->deserializePlugin(name, data, length));
    }

    void setPluginNamespace(char const* ns) noexcept override {
        mBuiltin->setPluginNamespace(ns);
    }

    char const* getPluginNamespace() const noexcept override {
        return mBuiltin->getPluginNamespace();
    }

private:
    static IPluginV2* wrap(IPluginV2* p) {
        auto* inner = static_cast<IPluginV2DynamicExt*>(p);
        if (inner == nullptr) {
            return nullptr;
        }
        auto* w = new (std::nothrow) MsdaPlugin(inner);
        if (w == nullptr) {
            inner->destroy();
        }
        return w;
    }

    IPluginCreator* mBuiltin;
};

} // namespace

// Swaps the built-in creator for the wrapping one. Call after initLibNvInferPlugins and before deserializing engines.
// Returns 1 when the override is active, 0 when the built-in creator is unavailable.
extern "C" int msda_plugin_override() {
    void* lib                 = dlopen("libnvinfer.so.10", RTLD_NOW | RTLD_NOLOAD);
    auto* getRegistry         = lib ? reinterpret_cast<IPluginRegistry* (*)()>(dlsym(lib, "getPluginRegistry")) : nullptr;
    IPluginRegistry* registry = getRegistry ? getRegistry() : nullptr;
    if (registry == nullptr) {
        std::fprintf(stderr, "msda_plugin_override: TensorRT plugin registry not found\n");
        return 0;
    }
    static std::mutex sMutex;
    static MsdaCreator* sCreator = nullptr;
    std::lock_guard<std::mutex> lock(sMutex);
    IPluginCreatorInterface* current = registry->getCreator(kName, kVersion, "");
    if (sCreator != nullptr && current == sCreator) {
        return 1;
    }
    if (current == nullptr || std::string(current->getInterfaceInfo().kind) != "PLUGIN CREATOR_V1") {
        std::fprintf(stderr, "msda_plugin_override: built-in %s version %s not registered\n", kName, kVersion);
        return 0;
    }
    std::unique_ptr<MsdaCreator> creator(new (std::nothrow) MsdaCreator(static_cast<IPluginCreator*>(current)));
    if (creator == nullptr) {
        return 0;
    }
    if (!registry->deregisterCreator(*current)) {
        std::fprintf(stderr, "msda_plugin_override: could not deregister the built-in %s\n", kName);
        return 0;
    }
    if (!registry->registerCreator(static_cast<IPluginCreatorInterface&>(*creator), "")) {
        std::fprintf(stderr, "msda_plugin_override: could not register the override\n");
        if (!registry->registerCreator(*current, "")) {
            std::fprintf(stderr, "msda_plugin_override: FATAL: built-in %s could not be restored\n", kName);
        }
        return 0;
    }
    sCreator = creator.release();
    return 1;
}
