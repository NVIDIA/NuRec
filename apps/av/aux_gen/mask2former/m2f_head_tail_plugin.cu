// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// TensorRT plugin "M2fHeadTail" (version 1, namespace "nre") running the deterministic semantic head tail of
// head_tail.cu (bilinear resize of the mask logits, sigmoid, and the per-class sum over queries) inside Mask2Former
// engines. Loaded with IPluginRegistry::loadLibrary (getCreators below).
//
// Inputs: mask_pred [B,100,Hm,Wm] fp16, cls [B,100,20] fp16. Output: [B,20,out_h,out_w] fp32, where out_h and out_w
// are the int32 plugin fields of the same name (the resize size of the exported graph).
#include "apps/av/aux_gen/mask2former/head_tail.h"

#include <NvInferRuntime.h>

#include <cstdint>
#include <new>
#include <string_view>

namespace {
namespace m2f {

using namespace nvinfer1;

constexpr char const* kName      = "M2fHeadTail";
constexpr char const* kVersion   = "1";
constexpr char const* kNamespace = "nre";
constexpr int64_t kQueries       = m2f_head_tail::kQueries;
constexpr int64_t kClasses       = m2f_head_tail::kClasses;
constexpr int64_t kMaxGridYZ     = 65535; // the kernels put rows and images on grid y and z

class M2fHeadTail final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    M2fHeadTail(int32_t out_h, int32_t out_w)
        : out_h_(out_h), out_w_(out_w) {
        fields_[0]  = PluginField("out_h", &out_h_, PluginFieldType::kINT32, 1);
        fields_[1]  = PluginField("out_w", &out_w_, PluginFieldType::kINT32, 1);
        collection_ = PluginFieldCollection{2, fields_};
    }
    M2fHeadTail(M2fHeadTail const&)            = delete; // the fields point at this object's members
    M2fHeadTail& operator=(M2fHeadTail const&) = delete;

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) M2fHeadTail(out_h_, out_w_); }

    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*,
                            int32_t nbOutputs) noexcept override {
        return nbInputs == 2 && nbOutputs == 1 && in[0].desc.dims.nbDims == 4 && in[1].desc.dims.nbDims == 3 ? 0 : 1;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t) const noexcept override {
        if (nbOutputs != 1) {
            return 1;
        }
        outputTypes[0] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
                            int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override {
        if (nbInputs != 2 || nbOutputs != 1 || inputs[0].nbDims != 4 || out_h_ <= 0 || out_w_ <= 0) {
            return 1;
        }
        outputs[0].nbDims = 4;
        outputs[0].d[0]   = inputs[0].d[0];
        outputs[0].d[1]   = exprBuilder.constant(kClasses);
        outputs[0].d[2]   = exprBuilder.constant(out_h_);
        outputs[0].d[3]   = exprBuilder.constant(out_w_);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t, int32_t) noexcept override {
        PluginTensorDesc const& d = inOut[pos].desc;
        return d.format == TensorFormat::kLINEAR && d.type == (pos < 2 ? DataType::kHALF : DataType::kFLOAT);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*,
                            int32_t) const noexcept override {
        return 0;
    }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        if (nbInputs != 2 || nbOutputs != 1) {
            return 1;
        }
        Dims const& m = in[0].dims;
        Dims const& c = in[1].dims;
        Dims const& o = out[0].dims;
        bool const ok = m.d[1] == kQueries && m.d[2] > 0 && m.d[3] > 0 && c.d[0] == m.d[0] && c.d[1] == kQueries &&
                        c.d[2] == kClasses && o.d[0] == m.d[0] && o.d[1] == kClasses && o.d[2] == out_h_ &&
                        o.d[3] == out_w_ && m.d[0] <= kMaxGridYZ && m.d[2] <= kMaxGridYZ && out_h_ <= kMaxGridYZ &&
                        m.d[0] * kQueries * m.d[2] * m.d[3] < INT32_MAX && m.d[0] * kClasses * o.d[2] * o.d[3] < INT32_MAX;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
                    void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (((reinterpret_cast<uintptr_t>(inputs[0]) | reinterpret_cast<uintptr_t>(outputs[0])) & 15) ||
            (reinterpret_cast<uintptr_t>(inputs[1]) & 7)) {
            return 1; // 16-byte vectors of mask_pred and out, 8-byte vectors of cls
        }
        Dims const& m = inputDesc[0].dims;
        return head_tail_fwd(stream, static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                             static_cast<float*>(outputs[0]), static_cast<int>(m.d[0]), static_cast<int>(m.d[2]),
                             static_cast<int>(m.d[3]), out_h_, out_w_);
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &collection_; }

private:
    int32_t out_h_;
    int32_t out_w_;
    PluginField fields_[2];
    PluginFieldCollection collection_;
};

class M2fHeadTailCreator final : public IPluginCreatorV3One {
public:
    M2fHeadTailCreator() {
        fields_[0]  = PluginField("out_h", nullptr, PluginFieldType::kINT32, 1);
        fields_[1]  = PluginField("out_w", nullptr, PluginFieldType::kINT32, 1);
        collection_ = PluginFieldCollection{2, fields_};
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t out_h = 0, out_w = 0;
        for (int32_t i = 0; fc && i < fc->nbFields; ++i) {
            PluginField const& f = fc->fields[i];
            if (f.name == nullptr || f.type != PluginFieldType::kINT32 || f.length != 1 || f.data == nullptr) {
                return nullptr;
            }
            int32_t const value = *static_cast<int32_t const*>(f.data);
            if (std::string_view(f.name) == "out_h") {
                out_h = value;
            } else if (std::string_view(f.name) == "out_w") {
                out_w = value;
            }
        }
        return out_h > 0 && out_w > 0 ? new (std::nothrow) M2fHeadTail(out_h, out_w) : nullptr;
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

private:
    PluginField fields_[2];
    PluginFieldCollection collection_;
};
} // namespace m2f
} // namespace

extern "C" {
// Entry points of IPluginRegistry::loadLibrary. The plugin does not use TensorRT's logger, so the finder is not kept.
void setLoggerFinder(nvinfer1::ILoggerFinder*) {}

nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) {
    static m2f::M2fHeadTailCreator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    nbCreators                                                 = 1;
    return creators;
}
}
