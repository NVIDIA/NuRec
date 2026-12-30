// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exercise consumers that include Windows headers before the public reader.
#ifdef _WIN32
#include <windows.h>
#endif
#include "packed_engine_reader.h"
#include <iostream>
#include <random>

using engine_pack::detail::throw_if;

#ifdef _WIN32
// Inspect actual OS protection/release, including every split placeholder.
void check_regions(void const* address, uint64_t size, bool released) {
    auto cursor = reinterpret_cast<uintptr_t>(address);
    auto end    = cursor + size;
    while (cursor < end) {
        MEMORY_BASIC_INFORMATION info;
        throw_if(!VirtualQuery(reinterpret_cast<void const*>(cursor), &info, sizeof(info)) || (released ? info.State != MEM_FREE : info.State != MEM_COMMIT || info.Protect != PAGE_READONLY), "Unexpected Windows region protection/lifetime");
        cursor = reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
    }
}
#endif

// Checks the contiguous engine view and that a misaligned extent mapping fails without copying.
void check_views(char const* archive, std::string_view engine, std::vector<std::string> const& bases,
                 engine_pack::Mapping const& expected) {
    if (engine_pack::VirtualView::alignment() == 4096 || engine_pack::VirtualView::alignment() == 65536) {
        uint8_t const* address;
        {
            engine_pack::MappedView view(archive, engine, bases);
            address = view.data();
            throw_if(view.size() != expected.size() || std::memcmp(address, expected.data(), expected.size()) || view.mapped_bytes + view.copied_bytes != view.size(), "Mapped view differs");
#ifdef _WIN32
            check_regions(address, view.size(), false);
#endif
            std::cout << "VIEW mapped=" << view.mapped_bytes << " copied=" << view.copied_bytes << " maps=" << view.map_calls << " ";
        }
#ifdef _WIN32
        check_regions(address, expected.size(), true);
#endif
        bool empty_failed = false;
        try {
            engine_pack::VirtualView empty(0, 1);
        } catch (std::runtime_error const& e) {
            empty_failed = std::string(e.what()) == "Cannot reserve an empty engine view";
        }
        throw_if(!empty_failed, "Empty engine view did not fail");
        auto page = engine_pack::VirtualView::alignment();
        if (expected.size() >= page) {
            bool failed = false;
            {
                engine_pack::VirtualView partial(4 * page, 2);
                address = partial.data();
                partial.map(expected, page, 0, page);
                try {
                    partial.map(expected, 2 * page, 1, page); // Misaligned file offset must fail, never copy.
                } catch (std::runtime_error const&) {
                    failed = true;
                }
            }
            throw_if(!failed, "Invalid extent mapping did not fail");
#ifdef _WIN32
            check_regions(address, 4 * page, true);
#endif
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc < 4)
            return 2;
        std::vector<std::string> bases(argv + 4, argv + argc);
        // The engine view ends before its backing string's terminator.
        std::string_view name(argv[2]);
        std::string padded_engine = std::string(name) + ".suffix";
        std::string_view engine(padded_engine.data(), name.size());
        engine_pack::Mapping expected(argv[3]);
        engine_pack::Reader reader(argv[1], engine, bases);
        check_views(argv[1], engine, bases, expected);
        throw_if(expected.size() != reader.size(), "Size differs");
        std::vector<uint8_t> buffer(65537);
        uint64_t offset = 0;
        while (offset < expected.size()) {
            auto got = reader.read(buffer.data(), buffer.size());
            throw_if(!got || std::memcmp(buffer.data(), expected.data() + offset, got), "Bytes differ");
            offset += got;
        }
        throw_if(reader.read(buffer.data(), 1), "EOF read failed");
        std::mt19937_64 rng(42);
        for (int i = 0; i < 1000; ++i) {
            auto start = rng() % (expected.size() + 1);
            auto count = rng() % buffer.size();
            throw_if(!reader.seek(start, 0), "SET seek failed");
            auto got = reader.read(buffer.data(), count);
            throw_if(got != (std::min)(count, expected.size() - start) || std::memcmp(buffer.data(), expected.data() + start, got), "Random read differs");
        }
        throw_if(!reader.seek(0, 2) || reader.position() != reader.size() || reader.seek(1, 2) || reader.seek(-1, 0), "Boundary seek failed");
        throw_if(reader.size() >= 2 && (!reader.seek(-1, 2) || !reader.seek(-1, 1) || reader.position() != reader.size() - 2), "Relative seek failed");
        std::cout << "PASS " << argv[2] << " " << expected.size() << " exact bytes and 1000 random reads\n";
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
