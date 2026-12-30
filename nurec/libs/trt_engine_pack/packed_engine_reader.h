// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Content-defined raw chunk reader. POSIX/Win32; no TensorRT or Python dependency.
#pragma once
#include "mapped_file.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace engine_pack {
// Use memcpy only when compiler byte order or a known Windows target proves little-endian storage.
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
inline constexpr bool kKnownLittleEndian = __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__;
#elif defined(_WIN32) && (defined(_M_IX86) || defined(_M_X64) || defined(_M_AMD64) || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_ARM64EC))
inline constexpr bool kKnownLittleEndian = true;
#else
inline constexpr bool kKnownLittleEndian = false;
#endif
namespace format {
inline constexpr char kMagic[]                   = "TRTPACK"; // Includes the terminating NUL byte.
inline constexpr uint64_t kWordBytes             = sizeof(uint64_t);
inline constexpr uint64_t kSha256Bytes           = 32;
inline constexpr uint64_t kHeaderBytes           = sizeof(kMagic) + 3 * kWordBytes;
inline constexpr uint64_t kMinEngineRecordBytes  = 4 * kWordBytes + kSha256Bytes;
inline constexpr uint64_t kChunkRecordBytes      = 2 * kWordBytes + kSha256Bytes;
inline constexpr uint64_t kMappingAlignmentBytes = 64 * 1024;
inline constexpr uint64_t kSmallPageBytes        = 4 * 1024;
inline constexpr uint64_t kMaxChunkBytes         = 8 * 1024 * 1024;
static_assert(CHAR_BIT == 8, "TRTPACK requires eight-bit bytes");
} // namespace format
namespace detail {
// Throws runtime_error with message when condition holds; otherwise returns normally.
inline void throw_if(bool condition, char const* message) {
    if (condition)
        throw std::runtime_error(message);
}
} // namespace detail
class MappedView;
class Reader {
    friend class MappedView;

public:
    Reader(std::string const& archive, std::string_view engine, std::vector<std::string> const& bases = {})
        : map_(archive) {
        uint64_t cursor               = 0;
        auto [files, chunks, payload] = consume_header(cursor);
        detail::throw_if(payload < format::kHeaderBytes || payload > map_.size() || files > (payload - format::kHeaderBytes) / format::kMinEngineRecordBytes || chunks > (payload - format::kHeaderBytes) / format::kChunkRecordBytes, "Invalid native index bounds");
        auto ids       = engine_chunk_ids(cursor, files, payload, engine);
        uint64_t table = cursor;
        detail::throw_if(table > payload || chunks > (payload - table) / format::kChunkRecordBytes, "Invalid chunk table");
        // Digest views borrow immutable bytes from the mappings retained below.
        std::unordered_map<std::string_view, Location> available;
        for (auto const& path : bases) {
            bases_.push_back(std::make_unique<Mapping>(path));
            index_chunks(*bases_.back(), available);
        }
        add_spans(ids, table, chunks, payload, available);
    }
    uint64_t size() const { return size_; }
    uint64_t position() const { return position_; }
    bool seek(int64_t offset, int origin) {
        int64_t base = origin == SEEK_SET ? 0 : origin == SEEK_CUR ? static_cast<int64_t>(position_)
                                                                   : static_cast<int64_t>(size_);
        if ((origin != SEEK_SET && origin != SEEK_CUR && origin != SEEK_END) || offset < -base || offset > static_cast<int64_t>(size_) - base)
            return false;
        position_ = static_cast<uint64_t>(base + offset);
        return true;
    }
    // One reader owns one cursor; callers serialize read/seek operations.
    uint64_t read(uint8_t* destination, uint64_t count) {
        auto bytes = (std::min)(count, size_ - position_);
        auto left  = bytes;
        for (auto span = std::upper_bound(spans_.begin(), spans_.end(), position_,
                                          [](uint64_t p, Span const& s) { return p < s.end; });
             left; ++span) {
            auto start = span == spans_.begin() ? 0 : (span - 1)->end;
            auto take  = (std::min)(left, span->end - position_);
            std::memcpy(destination + (bytes - left), span->mapping->data() + span->offset + position_ - start, take);
            position_ += take;
            left -= take;
        }
        return bytes;
    }

private:
    struct Span {
        uint64_t end, offset;
        Mapping const* mapping;
    };
    struct Location {
        uint64_t offset, size;
        Mapping const* mapping;
    };
    // Returns checked bytes without advancing; omitted map selects the native archive, pointers must be non-null.
    template <typename Map = std::nullptr_t>
    std::string_view require(uint64_t offset, uint64_t size, Map map = nullptr) const {
        auto const* source = &map_;
        if constexpr (!std::is_same_v<Map, std::nullptr_t>)
            source = map;
        detail::throw_if(offset > source->size() || size > source->size() - offset, std::is_same_v<Map, std::nullptr_t> ? "Truncated native archive" : "Truncated dependency archive");
        return {reinterpret_cast<char const*>(source->data() + offset), size};
    }
    // Acts on checked bytes, then advances cursor and returns the result; omission returns a borrowed view.
    template <typename Map = std::nullptr_t, typename Action = std::string_view (*)(std::string_view)>
    auto consume(
        uint64_t& cursor, uint64_t size, Map map = nullptr, Action action = [](std::string_view bytes) { return bytes; }) const {
        auto result = action(require(cursor, size, map));
        cursor += size;
        return result;
    }
    // Reads a little-endian word from the selected mapping and advances its cursor.
    template <typename Map = std::nullptr_t>
    uint64_t consume_word(uint64_t& cursor, Map map = nullptr) const {
        return consume(cursor, format::kWordBytes, map, [](std::string_view bytes) {
            uint64_t value = 0;
            if constexpr (kKnownLittleEndian)
                std::memcpy(&value, bytes.data(), bytes.size());
            else
                for (size_t i = 0; i < bytes.size(); ++i)
                    value |= static_cast<uint64_t>(static_cast<unsigned char>(bytes[i])) << (CHAR_BIT * i);
            return value;
        });
    }
    // Consumes magic and counts from map (native when omitted), preserving header error precedence.
    template <typename Map = std::nullptr_t>
    std::array<uint64_t, 3> consume_header(uint64_t& cursor, Map map = nullptr) const {
        constexpr bool native = std::is_same_v<Map, std::nullptr_t>;
        // Native short headers report invalid rather than truncated archives.
        detail::throw_if(native && map_.size() < format::kHeaderBytes, "Invalid native archive");
        require(cursor, format::kHeaderBytes, map);
        auto magic = consume(cursor, sizeof(format::kMagic), map);
        detail::throw_if(std::memcmp(magic.data(), format::kMagic, magic.size()), native ? "Invalid native archive" : "Invalid dependency archive");
        return {consume_word(cursor, map), consume_word(cursor, map), consume_word(cursor, map)};
    }
    // Walks the file manifest, records the engine's phase and size, and returns its chunk ids.
    std::vector<uint64_t> engine_chunk_ids(uint64_t& cursor, uint64_t files, uint64_t payload, std::string_view engine) {
        std::vector<uint64_t> ids;
        bool found = false;
        for (uint64_t i = 0; i < files; ++i) {
            auto name_size = consume_word(cursor);
            auto name      = consume(cursor, name_size);
            auto size      = consume_word(cursor);
            // SHA-256 was validated when exporting the trusted archive.
            consume(cursor, format::kSha256Bytes);
            auto phase = consume_word(cursor);
            detail::throw_if(phase >= format::kMappingAlignmentBytes, "Invalid mapping phase");
            auto count = consume_word(cursor);
            detail::throw_if(count > (payload - (std::min)(payload, cursor)) / format::kWordBytes, "Invalid file manifest");
            if (name == engine) {
                detail::throw_if(found || size > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()), "Duplicate or oversized engine");
                found  = true;
                phase_ = phase;
                size_  = size;
                ids.reserve(count);
                for (uint64_t j = 0; j < count; ++j)
                    ids.push_back(consume_word(cursor));
            } else {
                consume(cursor, count * format::kWordBytes);
            }
        }
        detail::throw_if(!found, "Engine missing from native archive");
        return ids;
    }
    void add_spans(std::vector<uint64_t> const& ids, uint64_t table, uint64_t chunks, uint64_t payload,
                   std::unordered_map<std::string_view, Location> const& available) {
        uint64_t end = 0;
        for (auto id : ids) {
            detail::throw_if(id >= chunks, "Invalid chunk reference");
            auto pos    = table + id * format::kChunkRecordBytes;
            auto offset = consume_word(pos), length = consume_word(pos);
            detail::throw_if(!length || length > format::kMaxChunkBytes || length > size_ - (std::min)(size_, end), "Invalid chunk bounds");
            Mapping const* source = &map_;
            if (!offset) {
                auto digest = consume(pos, format::kSha256Bytes);
                auto found  = available.find(digest);
                detail::throw_if(found == available.end() || found->second.size != length, "Missing or mismatched dependency chunk");
                offset = found->second.offset;
                source = found->second.mapping;
            } else {
                detail::throw_if(offset < payload, "Invalid chunk bounds");
                require(offset, length);
            }
            end += length;
            spans_.push_back({end, offset, source});
        }
        detail::throw_if(end != size_, "Engine size mismatch");
    }
    void index_chunks(Mapping const& map, std::unordered_map<std::string_view, Location>& available) const {
        uint64_t cursor               = 0;
        auto [files, chunks, payload] = consume_header(cursor, &map);
        detail::throw_if(payload < format::kHeaderBytes || payload > map.size() || files > (payload - format::kHeaderBytes) / format::kMinEngineRecordBytes, "Invalid dependency index bounds");
        for (uint64_t i = 0; i < files; ++i) {
            auto name_size = consume_word(cursor, &map);
            consume(cursor, name_size, &map);
            consume_word(cursor, &map); // Engine size.
            consume(cursor, format::kSha256Bytes, &map);
            detail::throw_if(consume_word(cursor, &map) >= format::kMappingAlignmentBytes, "Invalid dependency mapping phase");
            auto count = consume_word(cursor, &map);
            detail::throw_if(cursor > payload || count > (payload - cursor) / format::kWordBytes, "Invalid dependency manifest");
            consume(cursor, count * format::kWordBytes, &map);
        }
        detail::throw_if(cursor > payload || chunks > (payload - cursor) / format::kChunkRecordBytes, "Invalid dependency chunk table");
        for (uint64_t i = 0; i < chunks; ++i) {
            auto offset = consume_word(cursor, &map), size = consume_word(cursor, &map);
            auto digest = consume(cursor, format::kSha256Bytes, &map);
            detail::throw_if(!size || size > format::kMaxChunkBytes, "Invalid dependency chunk size");
            if (!offset)
                continue; // Other supplied archives must provide this content.
            detail::throw_if(offset < payload, "Invalid dependency chunk bounds");
            require(offset, size, &map);
            auto inserted = available.emplace(digest, Location{offset, size, &map});
            detail::throw_if(!inserted.second && inserted.first->second.size != size, "Conflicting dependency chunk size");
        }
    }
    Mapping map_;
    std::vector<std::unique_ptr<Mapping>> bases_;
    std::vector<Span> spans_;
    uint64_t size_{}, position_{}, phase_{};
};
// Presents shared file pages as one contiguous, read-only virtual engine.
// Unaligned boundary pages and incompatible page phases are copied explicitly.
class MappedView {
public:
    MappedView(std::string const& path, std::string_view engine, std::vector<std::string> const& bases = {})
        : reader_(path, engine, bases), page_(VirtualView::alignment()), view_(allocation_size(), reader_.spans_.size()), data_(view_.data() + reader_.phase_) {
        struct Extent {
            uint64_t logical, offset, length;
            Mapping const* mapping;
            uint64_t lead{}, interior{};
        };
        std::vector<Extent> extents;
        uint64_t logical = 0;
        for (auto const& span : reader_.spans_) {
            auto length = span.end - logical;
            if (!extents.empty() && extents.back().mapping == span.mapping && extents.back().offset + extents.back().length == span.offset)
                extents.back().length += length;
            else
                extents.push_back({logical, span.offset, length, span.mapping});
            logical = span.end;
        }
        for (auto& e : extents) {
            auto destination = reader_.phase_ + e.logical;
            e.lead           = e.length;
            if (destination % page_ == e.offset % page_)
                e.lead = std::min<uint64_t>(e.length, (page_ - destination % page_) % page_);
            e.interior = (e.length - e.lead) & ~(page_ - 1);
            if (e.interior) {
                view_.map(*e.mapping, destination + e.lead, e.offset + e.lead, e.interior);
                mapped_bytes += e.interior;
                ++map_calls;
            }
        }
        // Windows must replace all private placeholders before copying into
        // boundary regions. No address is released between reservation and use.
        view_.finish();
        for (auto e : extents) {
            auto dst = data_ + e.logical;
            auto src = e.mapping->data() + e.offset;
            std::memcpy(dst, src, e.lead);
            auto tail = e.length - e.lead - e.interior;
            std::memcpy(dst + e.lead + e.interior, src + e.lead + e.interior, tail);
            copied_bytes += e.lead + tail;
        }
        view_.protect();
    }
    MappedView(MappedView const&)            = delete;
    MappedView& operator=(MappedView const&) = delete;
    uint8_t const* data() const { return data_; }
    uint64_t size() const { return reader_.size_; }
    uint64_t mapped_bytes{}, copied_bytes{}, map_calls{};

private:
    uint64_t allocation_size() const {
        detail::throw_if(page_ != format::kSmallPageBytes && page_ != format::kMappingAlignmentBytes, "Mapped view requires 4 KiB or 64 KiB mapping alignment");
        auto padding = reader_.phase_ + page_ - 1;
        detail::throw_if(reader_.size_ > (std::numeric_limits<size_t>::max)() - padding, "Engine view exceeds address space");
        return std::max<uint64_t>((reader_.size_ + padding) & ~(page_ - 1), page_);
    }
    Reader reader_;
    uint64_t page_;
    VirtualView view_;
    uint8_t* data_;
};
} // namespace engine_pack
