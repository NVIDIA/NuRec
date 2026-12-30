// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Load two adjacent FP16 taps from a 4-byte-aligned address, with the L1 evict-first hint on SM70 and newer.
__device__ __forceinline__ __half2 load_tap_pair(__half2 const* address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t bits;
    asm("ld.global.nc.L1::evict_first.b32 %0, [%1];"
        : "=r"(bits)
        : "l"(address));
    return __half2(__half2_raw{static_cast<uint16_t>(bits), static_cast<uint16_t>(bits >> 16)});
#else
    return __ldg(address);
#endif
}

// magnitude with sign_source's sign. magnitude must have a clear sign bit, also when it is zero: that precondition
// lets a single OR replace copysignf, which also clears magnitude's sign bit.
__device__ __forceinline__ float copysign_nonnegative(float magnitude, float sign_source) {
    return __uint_as_float(__float_as_uint(magnitude) | (__float_as_uint(sign_source) & 0x80000000u));
}

// 8-byte vector store / load in shared memory. p is a shared-memory address, 8-byte aligned; the caller synchronizes
// with the threads that read or wrote it. The memory clobber keeps surrounding memory accesses in program order.
__device__ __forceinline__ void store_shared_int2(int2* p, int2 value) {
    unsigned const address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" ::"r"(address), "r"(value.x), "r"(value.y)
                 : "memory");
}

__device__ __forceinline__ int2 load_shared_int2(int2 const* p) {
    unsigned const address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    int2 value;
    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                 : "=r"(value.x), "=r"(value.y)
                 : "r"(address)
                 : "memory");
    return value;
}

// Enqueue one 16-byte global-to-shared copy with L1 bypass and an L2::256B fetch hint.
// Both addresses are 16-byte aligned. source_bytes is 16 to copy or 0 to zero-fill; the source
// address must remain valid in either case. kSourceOffsetBytes is a compile-time byte offset.
// The caller commits/waits for its copies, then synchronizes other readers of shared memory.
template <int kSourceOffsetBytes = 0>
__device__ __forceinline__ void copy_async_16b_l2_256b(unsigned dst_shared, void const* src_global, int source_bytes = 16) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1+%3], 16, %2;" ::"r"(dst_shared), "l"(src_global),
                 "r"(source_bytes), "n"(kSourceOffsetBytes)
                 : "memory");
}

// x / d correctly rounded (div.rn's IEEE quotient) for d in [1, 20] and x = 0 or in [2^-100, 2^64], given
// r = __frcp_rn(d), 1 / d correctly rounded: q0 = x * r, rem = fma(-d, q0, x) is exact and fma(r, rem, q0) is the
// correctly rounded quotient (one correction step from a correctly rounded reciprocal; operands, remainder and quotient
// stay normal or zero). Every step is an IEEE operation, so the result does not depend on the GPU; r is computed once
// per pixel.
__device__ __forceinline__ float quotient_rn(float x, float d, float r) {
    float const q0  = __fmul_rn(x, r);
    float const rem = __fmaf_rn(-d, q0, x);
    return __fmaf_rn(r, rem, q0);
}

// The IEEE quotient e / d (round to nearest even) for a numerator 0 <= e <= 1 and d in [1, 20], rcp = __frcp_rn(d),
// including numerators below 2^-100, whose quotient may be subnormal (div.rn takes its slow path for them).
// - E = e * 2^64 is exact and E is 0 or at least 2^-85, so Q = quotient_rn(E, d, rcp) is RN(E / d), the 24-bit IEEE
//   quotient, and R = E - d * Q is exactly representable (the remainder of a correctly rounded quotient), so
//   fma(-d, Q, E) is exact.
// - If Q >= 2^-62, the quotient e / d = (E / d) * 2^-64 is a normal number and RN commutes with the exact scaling by
//   2^-64: the IEEE quotient is Q * 2^-64.
// - Otherwise the IEEE quotient lies on the subnormal grid (multiples of 2^-149): it is RN_int(T) * 2^-149 with
//   T = (E / d) * 2^85. t = Q * 2^85 = RN24(T) is exact (t < 2^23), and since every half-integer below 2^23 is a
//   24-bit number, rounding to 24 bits never moves T across one: T and t round to the same integer unless t is
//   exactly a half-integer, where the sign of R = d * (E / d - Q) says on which side T lies (R = 0: T is that tie,
//   rounded to even). The integer n <= 2^23 times 2^-149 is exact.
// Straight-line code (both results are computed and selected, so the 20 classes' chains can be interleaved): for
// 0 <= t < 2^23, (t + 2^23) - 2^23 is t rounded to the nearest integer, ties to even (the sum's ulp is 1), t minus it is
// exact, and at a tie t +- 0.5 (exact) is the integer on R's side.
__device__ __forceinline__ float quotient_ieee(float e, float d, float rcp) {
    float const E      = __fmul_rn(e, 0x1p64f);
    float const Q      = quotient_rn(E, d, rcp);
    float const R      = __fmaf_rn(-d, Q, E);
    float const t      = __fmul_rn(Q, 0x1p85f);
    float const even   = __fsub_rn(__fadd_rn(t, 0x1p23f), 0x1p23f);
    float const half   = fabsf(__fsub_rn(t, even));
    float const toward = __fadd_rn(t, copysignf(0.5f, R));
    float const normal = __fmul_rn(Q, 0x1p-64f);
    float n, q;
    asm("{\n\t.reg .pred tie;\n\tsetp.eq.f32 tie, %2, 0f3F000000;\n\tsetp.ne.and.f32 tie, %3, 0f00000000, tie;\n\t"
        "selp.f32 %0, %4, %1, tie;\n\t}"
        : "=f"(n)
        : "f"(even), "f"(half), "f"(R), "f"(toward));
    float const subnormal = __fmul_rn(n, 0x1p-149f);
    asm("{\n\t.reg .pred big;\n\tsetp.ge.f32 big, %1, 0f20800000;\n\tselp.f32 %0, %2, %3, big;\n\t}"
        : "=f"(q)
        : "f"(Q), "f"(normal), "f"(subnormal));
    return q;
}

// The two taps of one class: q[0] and q[dx] (adjacent: dx = 1, folded into the address). Read-only path with an L2
// 256-byte fetch-size hint, unavailable through __ldg. Both global taps must be readable, 4-byte aligned
// and unmodified for the kernel's lifetime. kAdjacent requires dx = 1; kSourceOffsetBytes shifts both taps.
template <bool kAdjacent, int kSourceOffsetBytes = 0>
__device__ __forceinline__ void load_readonly_taps_l2_256b(float const* q, int dx, float& a, float& b) {
    if constexpr (kAdjacent)
        asm volatile("ld.global.nc.L2::256B.f32 %0, [%2+%3];\n\tld.global.nc.L2::256B.f32 %1, [%2+%4];"
                     : "=f"(a), "=f"(b)
                     : "l"(q), "n"(kSourceOffsetBytes), "n"(kSourceOffsetBytes + static_cast<int>(sizeof(float))));
    else
        asm volatile("ld.global.nc.L2::256B.f32 %0, [%2+%4];\n\tld.global.nc.L2::256B.f32 %1, [%3+%4];"
                     : "=f"(a), "=f"(b)
                     : "l"(q), "l"(q + dx), "n"(kSourceOffsetBytes));
}

constexpr int kMaxNegativeGlobalOffsetBytes = 1 << 23;

// Two adjacent taps in each of two class planes. q addresses the later plane; kPlane floats before it
// addresses the earlier one. All four global floats must be readable and 4-byte aligned. kPlane > 0 and
// 4 * kPlane <= 2^23 preserve the signed immediate offsets. The loads bypass L1 and retain the L2::256B hint.
template <int kPlane>
__device__ __forceinline__ void load_readonly_class_pair_l2_256b(float const* q, float& a0, float& b0,
                                                                 float& a1, float& b1) {
    static_assert(kPlane > 0 && sizeof(float) * kPlane <= kMaxNegativeGlobalOffsetBytes);
    load_readonly_taps_l2_256b<true, -static_cast<int>(sizeof(float)) * kPlane>(q, 1, a0, b0);
    load_readonly_taps_l2_256b<true>(q, 1, a1, b1);
}

// Enqueue five 16-byte chunks, one per class, into shared rows spaced 128 bytes apart. dst is a
// 16-byte-aligned shared byte address; src is a 16-byte-aligned global pointer into class 1, with plane
// floats between classes. size is 16 to copy or 0 to zero-fill (the clamped source remains valid).
// enable=false enqueues nothing, including no zero-fill. The caller commits/waits for its thread's copies,
// then synchronizes readers. kPlane != 0 must equal plane and fit the signed immediate address offsets.
// The copy primitive retains zero-fill, L1 bypass and L2::256B, which __pipeline_memcpy_async does not expose.
template <int kPlane>
__device__ __forceinline__ void copy_async_five_class_chunks_l2_256b(int size, unsigned dst, float const* src, int plane, bool enable = true) {
    if (!enable)
        return;
    constexpr unsigned kSharedClassBytes = 128;
    if constexpr (kPlane != 0) {
        static_assert(kPlane > 0 && sizeof(float) * kPlane <= kMaxNegativeGlobalOffsetBytes);
        float const* const third  = src + 2 * static_cast<int64_t>(kPlane);
        float const* const fourth = src + 3 * static_cast<int64_t>(kPlane);
        copy_async_16b_l2_256b<-static_cast<int>(sizeof(float)) * kPlane>(dst, src, size);
        copy_async_16b_l2_256b(dst + kSharedClassBytes, src, size);
        copy_async_16b_l2_256b<-static_cast<int>(sizeof(float)) * kPlane>(dst + 2 * kSharedClassBytes, third, size);
        copy_async_16b_l2_256b(dst + 3 * kSharedClassBytes, third, size);
        copy_async_16b_l2_256b(dst + 4 * kSharedClassBytes, fourth, size);
    } else {
        copy_async_16b_l2_256b(dst, src - plane, size);
        copy_async_16b_l2_256b(dst + kSharedClassBytes, src, size);
        copy_async_16b_l2_256b(dst + 2 * kSharedClassBytes, src + plane, size);
        copy_async_16b_l2_256b(dst + 3 * kSharedClassBytes, src + 2 * static_cast<int64_t>(plane), size);
        copy_async_16b_l2_256b(dst + 4 * kSharedClassBytes, src + 3 * static_cast<int64_t>(plane), size);
    }
}

// Load one float from a 4-byte-aligned shared byte address. The caller waits for pending asynchronous
// writes and synchronizes with other writers first; this load itself supplies no synchronization.
__device__ __forceinline__ float load_shared_float(unsigned address) {
    float value;
    asm volatile("ld.shared.f32 %0, [%1];"
                 : "=f"(value)
                 : "r"(address));
    return value;
}
