// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native TensorRT 10.13 streaming adapter for verified, trusted raw archives.
#pragma once
#include "packed_engine_reader.h"
#include <NvInferRuntime.h>
#include <cstddef>
#include <cstring>
#include <cuda_runtime_api.h>
#include <memory>

namespace engine_pack {
class TensorRTReader final : public nvinfer1::IStreamReaderV2 {
public:
    TensorRTReader(std::string const& archive, std::string_view engine, std::vector<std::string> const& bases = {})
        : view_(archive, engine, bases) {}
    int64_t read(void* destination, int64_t bytes, cudaStream_t stream) noexcept override {
        if (bytes < 0)
            return -1;
        if (!bytes)
            return 0;
        try {
            cudaPointerAttributes attrs{};
            auto status = cudaPointerGetAttributes(&attrs, destination);
            bool device = status == cudaSuccess && attrs.type == cudaMemoryTypeDevice;
            if (status != cudaSuccess) {
                if (status != cudaErrorInvalidValue)
                    return -1;
                cudaGetLastError(); // An ordinary unregistered host pointer on older CUDA runtimes.
            }
            ++calls;
            auto n = std::min<uint64_t>(bytes, view_.size() - position_);
            if (device) {
                if (!copy_to_device(static_cast<uint8_t*>(destination), view_.data() + position_, n, attrs.device, stream))
                    return -1;
            } else {
                std::memcpy(destination, view_.data() + position_, n);
            }
            position_ += n;
            if (device)
                ++device_reads;
            return static_cast<int64_t>(n);
        } catch (...) {
            return -1;
        }
    }
    bool seek(int64_t offset, nvinfer1::SeekPosition where) noexcept override {
        int origin   = static_cast<int>(where);
        int64_t base = origin == SEEK_SET ? 0 : origin == SEEK_CUR ? position_
                                                                   : view_.size();
        if ((origin != SEEK_SET && origin != SEEK_CUR && origin != SEEK_END) || offset < -base || offset > static_cast<int64_t>(view_.size()) - base)
            return false;
        position_ = static_cast<uint64_t>(base + offset);
        return true;
    }
    uint64_t calls{}, device_reads{};

private:
    static constexpr size_t staging_capacity = 32 * 1024 * 1024;

    struct FreePinned {
        void operator()(std::byte* buffer) const noexcept { cudaFreeHost(buffer); }
    };

    static bool use_pinned_staging(int device) noexcept {
        int uses_host_page_tables = 0;
        return cudaDeviceGetAttribute(&uses_host_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables,
                                      device) == cudaSuccess &&
               uses_host_page_tables != 0;
    }

    bool copy_to_device(uint8_t* destination, uint8_t const* source, size_t bytes, int device, cudaStream_t stream) noexcept {
        if (!bytes)
            return true;
        if (use_pinned_staging(device))
            return copy_with_pinned_staging(destination, source, bytes, stream);
        return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }

    bool copy_with_pinned_staging(uint8_t* destination, uint8_t const* source, size_t bytes, cudaStream_t stream) noexcept {
        if (!staging_) {
            void* buffer = nullptr;
            auto status  = cudaMallocHost(&buffer, staging_capacity);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            }
            if (status != cudaSuccess)
                return false;
            staging_.reset(static_cast<std::byte*>(buffer));
        }
        for (size_t offset = 0; offset < bytes;) {
            const size_t chunk = std::min(staging_capacity, bytes - offset);
            std::memcpy(staging_.get(), source + offset, chunk);
            if (cudaMemcpyAsync(destination + offset, staging_.get(), chunk, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return false;
            // The same host buffer supplies the next chunk.
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                return false;
            offset += chunk;
        }
        return true;
    }

    MappedView view_;
    uint64_t position_{};
    std::unique_ptr<std::byte, FreePinned> staging_;
};
} // namespace engine_pack
