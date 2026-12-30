// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace engine_pack {
// Owns the immutable archive and its read-only mapping. Retain the same file
// object for all extent mappings rather than reopening its pathname.
class Mapping {
public:
    explicit Mapping(std::string const& path) {
        try {
#ifdef _WIN32
            auto count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
            if (!count)
                throw std::runtime_error("Invalid UTF-8 engine/pack path");
            std::wstring wide(count, L'\0');
            if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), count))
                throw std::runtime_error("Cannot convert engine/pack path");
            file_ = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file_ == INVALID_HANDLE_VALUE)
                throw std::runtime_error("Cannot open engine/pack");
            LARGE_INTEGER size;
            if (!GetFileSizeEx(file_, &size) || size.QuadPart <= 0)
                throw std::runtime_error("Invalid file size");
            size_ = static_cast<uint64_t>(size.QuadPart);
#else
            file_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (file_ < 0)
                throw std::runtime_error("Cannot open engine/pack");
            struct stat st {};
            if (fstat(file_, &st) != 0 || st.st_size <= 0)
                throw std::runtime_error("Invalid file size");
            size_   = static_cast<uint64_t>(st.st_size);
#endif
            if (size_ > (std::numeric_limits<size_t>::max)())
                throw std::runtime_error("Engine/pack exceeds address space");
#ifdef _WIN32
            section_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!section_)
                throw std::runtime_error("Cannot create engine/pack mapping");
            data_ = static_cast<uint8_t*>(MapViewOfFile(section_, FILE_MAP_READ, 0, 0, 0));
            if (!data_)
                throw std::runtime_error("Cannot map engine/pack");
#else
            void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file_, 0);
            if (p == MAP_FAILED)
                throw std::runtime_error("Cannot mmap engine/pack");
            data_ = static_cast<uint8_t*>(p);
#endif
        } catch (...) {
            release();
            throw;
        }
    }
    ~Mapping() { release(); }
    Mapping(Mapping const&)            = delete;
    Mapping& operator=(Mapping const&) = delete;
    uint8_t const* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
    friend class VirtualView;
    void release() noexcept {
#ifdef _WIN32
        if (data_)
            UnmapViewOfFile(data_);
        if (section_)
            CloseHandle(section_);
        if (file_ != INVALID_HANDLE_VALUE)
            CloseHandle(file_);
#else
        if (data_)
            munmap(data_, size_);
        if (file_ >= 0)
            close(file_);
#endif
    }
    uint8_t* data_{};
    uint64_t size_{};
#ifdef _WIN32
    HANDLE file_{INVALID_HANDLE_VALUE}, section_{};
#else
    int file_{-1};
#endif
};

// Owns a contiguous address reservation with file-backed interiors and private
// boundary pages. map() accepts increasing, nonoverlapping aligned extents;
// finish() commits remaining boundary space before the caller copies into it.
// Mapping failures are errors, never a full-engine copy fallback.
class VirtualView {
public:
    static uint64_t alignment() {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwAllocationGranularity;
#else
        return static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
#endif
    }
    VirtualView(uint64_t size, size_t max_extents)
        : size_(size) {
        if (size_ == 0)
            throw std::runtime_error("Cannot reserve an empty engine view");
#ifdef _WIN32
        auto module = GetModuleHandleW(L"kernelbase.dll");
        alloc_      = reinterpret_cast<decltype(alloc_)>(reinterpret_cast<void*>(GetProcAddress(module, "VirtualAlloc2")));
        map_        = reinterpret_cast<decltype(map_)>(reinterpret_cast<void*>(GetProcAddress(module, "MapViewOfFile3")));
        if (!alloc_ || !map_)
            throw std::runtime_error("Engine views require Windows 10 1803 or later placeholder mapping APIs");
        // Each mapped extent can introduce one private gap; reserve bookkeeping
        // before owning OS resources so recording a successful split cannot throw.
        if (max_extents > (regions_.max_size() - 1) / 2)
            throw std::runtime_error("Too many engine extents");
        regions_.reserve(2 * max_extents + 1);
        raw_ = static_cast<uint8_t*>(alloc_(GetCurrentProcess(), nullptr, size_, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0));
        if (!raw_)
            throw std::runtime_error("Cannot reserve engine view");
#else
        (void)max_extents;
        void* raw = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED)
            throw std::runtime_error("Cannot reserve engine view");
        raw_ = static_cast<uint8_t*>(raw);
#endif
    }
    ~VirtualView() {
#ifdef _WIN32
        for (auto region : regions_) {
            if (region.mapped)
                UnmapViewOfFile(region.address);
            else
                VirtualFree(region.address, 0, MEM_RELEASE);
        }
        if (tail_ < size_)
            VirtualFree(raw_ + tail_, 0, MEM_RELEASE);
#else
        munmap(raw_, size_);
#endif
    }
    VirtualView(VirtualView const&)            = delete;
    VirtualView& operator=(VirtualView const&) = delete;
    uint8_t* data() const { return raw_; }
    void map(Mapping const& file, uint64_t destination, uint64_t offset, uint64_t size) {
#ifdef _WIN32
        commit_gap(destination - tail_);
        auto address = take(size);
        if (!map_(file.section_, GetCurrentProcess(), address, offset, size, MEM_REPLACE_PLACEHOLDER, PAGE_READONLY, nullptr, 0))
            throw std::runtime_error("Cannot map engine extent");
        regions_.back().mapped = true;
#else
        if (mmap(raw_ + destination, size, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.file_, offset) == MAP_FAILED)
            throw std::runtime_error("Cannot map engine extent");
#endif
    }
    void finish() {
#ifdef _WIN32
        commit_gap(size_ - tail_);
#endif
    }
    void protect() {
#ifdef _WIN32
        for (auto region : regions_) {
            DWORD previous;
            if (!region.mapped && !VirtualProtect(region.address, region.size, PAGE_READONLY, &previous))
                throw std::runtime_error("Cannot protect engine view");
        }
#else
        if (mprotect(raw_, size_, PROT_READ))
            throw std::runtime_error("Cannot protect engine view");
#endif
    }

private:
    uint8_t* raw_{};
    uint64_t size_{};
#ifdef _WIN32
    // take() splits the remaining placeholder without ever releasing its address
    // range. Every split remains owned even if replacement or protection fails.
    uint8_t* take(uint64_t size) {
        auto address = raw_ + tail_;
        if (size < size_ - tail_ && !VirtualFree(address, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER))
            throw std::runtime_error("Cannot split engine placeholder");
        regions_.push_back({address, size, false});
        tail_ += size;
        return address;
    }
    void commit_gap(uint64_t size) {
        if (size && !alloc_(GetCurrentProcess(), take(size), size, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0))
            throw std::runtime_error("Cannot commit engine boundary pages");
    }
    struct Region {
        uint8_t* address;
        uint64_t size;
        bool mapped;
    };
    std::vector<Region> regions_;
    uint64_t tail_{};
    decltype(&VirtualAlloc2) alloc_{};
    decltype(&MapViewOfFile3) map_{};
#endif
};
} // namespace engine_pack
