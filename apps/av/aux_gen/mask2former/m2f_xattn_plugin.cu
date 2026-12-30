// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// TensorRT plugins (version 1, namespace "nre") for the Mask2Former decoder, loaded with IPluginRegistry::loadLibrary
// (getCreators below). "M2fMaskedXattn" runs the deterministic masked cross-attention of masked_attention.cu;
// "M2fXattnFromFeatures" takes Q, K, V,
// embeddings and features, and passes a bit-packed mask to attention through its workspace.
//
// Inputs (heads folded into the batch, N = 8 * B): q [N,100,32] fp16 (already scaled), k [N,L,32] fp16,
// v [N,L,32] fp16, mask [B,100,L] fp16 (non-zero = masked; the mask is shared by the 8 heads of a batch).
// Output: [N,100,32] fp16. TensorRT 10.13 rejects bool and int8 plugin inputs and UInt8 tensors inside a network, so
// the mask arrives as fp16 and is turned into the kernel's byte mask in the workspace.
//
// M2fXattnFromFeatures adds FP16 embeddings [B,Q,C] and features [B,C,Hf,Wf] in place of the external mask.
// The fields out_h and out_w (int32) specify the internal mask resolution, with out_h * out_w == L.
#include "apps/av/aux_gen/mask2former/attn_mask.h"
#include "apps/av/aux_gen/mask2former/masked_attention.h"

#include <NvInferRuntime.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <string_view>

namespace {
__global__ void mask_to_bytes(__half const* __restrict__ in, uint8_t* __restrict__ out, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = (__half_as_ushort(in[i]) & 0x7fff) != 0;
    }
}

constexpr int kMaskThreads       = 256;  // threads per mask_to_bytes block
constexpr int64_t kMaxMaskBlocks = 4096; // grid-stride beyond this
constexpr size_t kWorkspaceAlign = 256;  // start of the kernel workspace after the converted mask

size_t align_up(size_t bytes) {
    return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// Converted mask followed by the kernel workspace.
size_t workspace_bytes(int B, int L) {
    return align_up(static_cast<size_t>(B) * m2f_xattn::kQueries * L) + xattn_workspace_bytes(B, L);
}

namespace m2f {

using namespace nvinfer1;

constexpr char const* kName      = "M2fMaskedXattn";
constexpr char const* kVersion   = "1";
constexpr char const* kNamespace = "nre";
constexpr int64_t kHeads         = m2f_xattn::kHeads;
constexpr int64_t kQueries       = m2f_xattn::kQueries;
constexpr int64_t kDim           = m2f_xattn::kHeadDim;

PluginFieldCollection const kNoFields{0, nullptr};

bool attention_shape_matches(PluginTensorDesc const* in, int64_t N, int64_t L) {
    return N % kHeads == 0 && in[0].dims.d[1] == kQueries && in[0].dims.d[2] == kDim &&
           in[1].dims.d[0] == N && in[1].dims.d[1] == L && in[1].dims.d[2] == kDim && in[2].dims.d[0] == N &&
           in[2].dims.d[1] == L && in[2].dims.d[2] == kDim && L >= 0 && L <= INT32_MAX / (kHeads * kQueries) &&
           N >= 0 && N <= INT32_MAX / kQueries / std::max<int64_t>(L, 1);
}

class M2fMaskedXattn final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) M2fMaskedXattn(); }

    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*,
                            int32_t nbOutputs) noexcept override {
        if (nbInputs != 4 || nbOutputs != 1) {
            return 1;
        }
        for (int i = 0; i < 4; ++i) {
            if (in[i].desc.dims.nbDims != 3) {
                return 1;
            }
        }
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t) const noexcept override {
        if (nbOutputs != 1) {
            return 1;
        }
        outputTypes[0] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
                            int32_t nbOutputs, IExprBuilder&) noexcept override {
        if (nbInputs != 4 || nbOutputs != 1 || inputs[0].nbDims != 3) {
            return 1;
        }
        outputs[0] = inputs[0];
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t, int32_t) noexcept override {
        PluginTensorDesc const& d = inOut[pos].desc;
        return d.format == TensorFormat::kLINEAR && d.type == DataType::kHALF;
    }

    // The engine stores one workspace size: the largest over every key count L of the profile at the largest batch.
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t, DynamicPluginTensorDesc const*,
                            int32_t) const noexcept override {
        int64_t const limit = INT32_MAX / (kHeads * kQueries);
        int const B         = static_cast<int>(std::clamp<int64_t>(inputs[0].max.d[0] / kHeads, 0, limit));
        int const lmin      = static_cast<int>(std::clamp<int64_t>(inputs[1].min.d[1], 0, limit));
        int const lmax      = static_cast<int>(std::clamp<int64_t>(inputs[1].max.d[1], 0, limit));
        size_t bytes        = 0;
        for (int L = lmin; L <= lmax; ++L) {
            bytes = std::max(bytes, workspace_bytes(B, L));
        }
        return bytes;
    }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const*, int32_t nbOutputs) noexcept override {
        if (nbInputs != 4 || nbOutputs != 1) {
            return 1;
        }
        int64_t const N = in[0].dims.d[0];
        int64_t const L = in[1].dims.d[1];
        bool const ok   = attention_shape_matches(in, N, L) && in[3].dims.d[0] == N / kHeads &&
                        in[3].dims.d[1] == kQueries && in[3].dims.d[2] == L;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
                    void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        if ((reinterpret_cast<uintptr_t>(inputs[1]) | reinterpret_cast<uintptr_t>(inputs[2])) & 15) {
            return 1; // the kernel loads k and v in 16-byte vectors
        }
        int const B     = static_cast<int>(inputDesc[0].dims.d[0] / kHeads);
        int const L     = static_cast<int>(inputDesc[1].dims.d[1]);
        int64_t const n = static_cast<int64_t>(B) * kQueries * L;
        auto* mask      = static_cast<uint8_t*>(workspace);
        if (n > 0) {
            mask_to_bytes<<<static_cast<unsigned>(std::min<int64_t>((n + kMaskThreads - 1) / kMaskThreads, kMaxMaskBlocks)),
                            kMaskThreads, 0, stream>>>(
                static_cast<__half const*>(inputs[3]), mask, n);
        }
        return xattn_fwd(stream, static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                         static_cast<__half const*>(inputs[2]), mask, kQueries * L, static_cast<__half*>(outputs[0]),
                         mask + align_up(static_cast<size_t>(n)), B, L);
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &kNoFields; }
};

class M2fMaskedXattnCreator final : public IPluginCreatorV3One {
public:
    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) M2fMaskedXattn();
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &kNoFields; }
    AsciiChar const* getPluginName() const noexcept override { return kName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }
};

constexpr char const* kCombinedName = "M2fXattnFromFeatures";
constexpr int64_t kMaxMaskRows      = 65535; // Maximum supported number of mask rows.

size_t packed_mask_bytes(int B, int L) {
    constexpr int kWordBits = 32;
    return align_up(static_cast<size_t>(B) * kQueries * ((L - 1) / kWordBits + 1) * sizeof(uint32_t));
}

class M2fXattnFromFeatures final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    static constexpr int kEmbedInput   = 3;
    static constexpr int kFeatureInput = kEmbedInput + 1;
    static constexpr int kInputs       = kFeatureInput + 1;

public:
    M2fXattnFromFeatures(int32_t out_h, int32_t out_w)
        : out_h_(out_h), out_w_(out_w) {
        fields_[0]  = PluginField("out_h", &out_h_, PluginFieldType::kINT32, 1);
        fields_[1]  = PluginField("out_w", &out_w_, PluginFieldType::kINT32, 1);
        collection_ = PluginFieldCollection{2, fields_};
    }
    M2fXattnFromFeatures(M2fXattnFromFeatures const&)            = delete; // the fields point at this object's members
    M2fXattnFromFeatures& operator=(M2fXattnFromFeatures const&) = delete;

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) M2fXattnFromFeatures(out_h_, out_w_); }

    AsciiChar const* getPluginName() const noexcept override { return kCombinedName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*,
                            int32_t nbOutputs) noexcept override {
        if (nbInputs != kInputs || nbOutputs != 1)
            return 1;
        for (int i = 0; i < kInputs; ++i) {
            if (in[i].desc.dims.nbDims != (i == kFeatureInput ? 4 : 3))
                return 1;
        }
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t) const noexcept override {
        if (nbOutputs != 1) {
            return 1;
        }
        outputTypes[0] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
                            int32_t nbOutputs, IExprBuilder&) noexcept override {
        if (nbInputs != kInputs || nbOutputs != 1 || inputs[0].nbDims != 3)
            return 1;
        outputs[0] = inputs[0];
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t, int32_t) noexcept override {
        PluginTensorDesc const& d = inOut[pos].desc;
        return d.format == TensorFormat::kLINEAR && d.type == DataType::kHALF;
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t, DynamicPluginTensorDesc const*,
                            int32_t) const noexcept override {
        // L is fixed by the plugin fields, so the maximum workspace is at the largest valid batch.
        int const B = static_cast<int>(std::clamp<int64_t>(inputs[kEmbedInput].max.d[0], 0, kMaxMaskRows / kQueries));
        int const L = out_h_ * out_w_;
        return packed_mask_bytes(B, L) + xattn_workspace_bytes(B, L);
    }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        if (nbInputs != kInputs || nbOutputs != 1)
            return 1;
        Dims const& e   = in[kEmbedInput].dims;
        Dims const& f   = in[kFeatureInput].dims;
        int64_t const B = e.d[0], Q = e.d[1], C = e.d[2];
        if (B < 0 || Q < 0 || B > INT32_MAX || Q > INT32_MAX || C <= 0 || C > INT32_MAX ||
            B * Q > kMaxMaskRows || f.d[0] != B || f.d[1] != C || f.d[2] <= 0 || f.d[3] <= 0 ||
            f.d[2] > INT32_MAX / f.d[3])
            return 1;
        int const L     = out_h_ * out_w_;
        Dims const& o   = out[0].dims;
        int64_t const N = B * kHeads;
        return Q == kQueries && in[0].dims.d[0] == N && attention_shape_matches(in, N, L) &&
                       o.d[0] == N && o.d[1] == kQueries && o.d[2] == kDim
                   ? 0
                   : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
                    void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        Dims const& e = inputDesc[kEmbedInput].dims;
        Dims const& f = inputDesc[kFeatureInput].dims;
        int const B = static_cast<int>(e.d[0]), Q = static_cast<int>(e.d[1]), C = static_cast<int>(e.d[2]);
        int const Hf = static_cast<int>(f.d[2]), Wf = static_cast<int>(f.d[3]);
        auto const* embed    = static_cast<__half const*>(inputs[kEmbedInput]);
        auto const* features = static_cast<__half const*>(inputs[kFeatureInput]);
        auto* out            = static_cast<__half*>(outputs[0]);
        if (B == 0)
            return 0;
        if ((reinterpret_cast<uintptr_t>(inputs[1]) | reinterpret_cast<uintptr_t>(inputs[2])) & 15)
            return 1;
        auto* mask = static_cast<uint32_t*>(workspace);
        if (attn_mask_fwd_packed(stream, embed, features, mask, B, Q, C, Hf, Wf, out_h_, out_w_) != 0)
            return 1;
        int const L = out_h_ * out_w_;
        return xattn_fwd_packed(stream, static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                                static_cast<__half const*>(inputs[2]), mask, out,
                                static_cast<char*>(workspace) + packed_mask_bytes(B, L), B, L);
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &collection_; }

private:
    int32_t out_h_;
    int32_t out_w_;
    PluginField fields_[2];
    PluginFieldCollection collection_;
};

class M2fXattnFromFeaturesCreator final : public IPluginCreatorV3One {
public:
    M2fXattnFromFeaturesCreator() {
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
        return out_h > 0 && out_w > 0 && int64_t{out_h} * out_w <= INT32_MAX - 63
                   ? new (std::nothrow) M2fXattnFromFeatures(out_h, out_w)
                   : nullptr;
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    AsciiChar const* getPluginName() const noexcept override { return kCombinedName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kNamespace; }

private:
    PluginField fields_[2];
    PluginFieldCollection collection_;
};
} // namespace m2f
} // namespace

extern "C" {
// Entry points of IPluginRegistry::loadLibrary. The plugin does not log, so the logger finder is not kept.
void setLoggerFinder(nvinfer1::ILoggerFinder*) {}

nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) {
    static m2f::M2fMaskedXattnCreator xattn;
    static m2f::M2fXattnFromFeaturesCreator combined;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&xattn, &combined};
    nbCreators                                                 = sizeof(creators) / sizeof(creators[0]);
    return creators;
}
}
