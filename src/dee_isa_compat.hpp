#ifndef DEE_ISA_COMPAT_HPP
#define DEE_ISA_COMPAT_HPP

// dee_isa_compat.hpp — Zen 3 (AVX2/FMA/F16C/BMI2, no AVX-VNNI, no GFNI) ISA shim.
//
// dynamic-engram-engine upstream is built with -march=gracemont and uses two
// instruction families that Zen 3 (Ryzen 5000 / Cezanne) does not have:
//
//   * _mm256_dpbusd_epi32           (vpdpbusd,  AVX-VNNI)  — 80 call sites
//   * _mm256_gf2p8affine_epi64_epi8 (vgf2p8affineqb, GFNI) — 11 call sites
//
// This header provides bit-exact AVX2 emulations and macro-shadows the upstream
// intrinsic names, so no engine source file is modified. It is completely inert
// unless DEE_ISA_COMPAT is defined and truthy (the CMake znver3 target does that).
//
// IMPORTANT: include this header BEFORE any engine header. It pulls in
// <immintrin.h> itself first — the shadowing macros are defined only after
// immintrin.h's own declarations have been parsed, so nothing upstream breaks.
//
// Semantics (Intel SDM):
//   vpdpbusd      : per int32 lane: acc += sum_{j=0..3} a.u8[j] * b.s8[j],
//                   wraparound, NO saturation.
//   vgf2p8affineqb: per qword (4 qwords per ymm): matrix rows are the 8 bytes
//                   of the A qword:
//                   out.byte[i].bit[k] = parity(A.byte[k] & in.byte[i])
//                                       ^ b.byte[i].bit[k]

#include <immintrin.h>

#if defined(DEE_ISA_COMPAT) && DEE_ISA_COMPAT

namespace dee {
namespace avx2 {

// ---------------------------------------------------------------------------
// bit-exact AVX2 emulation of vpdpbusd (AVX-VNNI)
// ---------------------------------------------------------------------------
// acc[i] += a[4i..4i+3] . b[4i..4i+3]  (u8 * s8, summed, int32 wraparound)
//
// Widen both operands to 16-bit (a zero-extended, b sign-extended), use
// vpmaddwd (_mm256_madd_epi16, exact: products |<=32385|, pair sums |<=64770|),
// then horizontally add adjacent pairs with vphaddd. vphaddd(lo, hi) per
// 128-bit lane yields [lo0+lo1, lo2+lo3, hi0+hi1, hi2+hi3], which is exactly
// vpdpbusd's 4 destination dwords (bytes 0-3, 4-7, 8-11, 12-15). No saturation
// occurs on any intermediate, so the result is bit-identical.
inline __m256i dpbusd_epi32(__m256i acc, __m256i a, __m256i b) noexcept {
    const __m256i zero  = _mm256_setzero_si256();
    const __m256i bsign = _mm256_cmpgt_epi8(zero, b);          // 0xFF where b < 0
    const __m256i a_lo  = _mm256_unpacklo_epi8(a, zero);       // a[0..7]  -> u16
    const __m256i b_lo  = _mm256_unpacklo_epi8(b, bsign);      // b[0..7]  -> s16
    const __m256i a_hi  = _mm256_unpackhi_epi8(a, zero);       // a[8..15] -> u16
    const __m256i b_hi  = _mm256_unpackhi_epi8(b, bsign);      // b[8..15] -> s16
    const __m256i lo    = _mm256_madd_epi16(a_lo, b_lo);       // pair sums 0..3
    const __m256i hi    = _mm256_madd_epi16(a_hi, b_hi);       // pair sums 4..7
    return _mm256_add_epi32(acc, _mm256_hadd_epi32(lo, hi));
}

namespace detail {

// Per-byte parity: bit0 of each byte = XOR of that byte's 8 bits.
// 16-bit-lane shifts are masked so no bit ever crosses a byte boundary.
inline __m256i byte_parity_epi8(__m256i v) noexcept {
    const __m256i m0f = _mm256_set1_epi8(static_cast<char>(0x0F));
    const __m256i m03 = _mm256_set1_epi8(static_cast<char>(0x03));
    const __m256i m01 = _mm256_set1_epi8(static_cast<char>(0x01));
    // 8 -> 4 bits
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    v = _mm256_and_si256(_mm256_xor_si256(v, hi), m0f);
    // 4 -> 2 bits
    hi = _mm256_and_si256(_mm256_srli_epi16(v, 2), m03);
    v = _mm256_and_si256(_mm256_xor_si256(v, hi), m03);
    // 2 -> 1 bit
    hi = _mm256_and_si256(_mm256_srli_epi16(v, 1), m01);
    v = _mm256_and_si256(_mm256_xor_si256(v, hi), m01);
    return v;                                                  // bit0 = parity
}

// Per-k shuffle index tables: destination byte j selects A.byte[k] of its own
// qword — vpshufb index = ((j>>3)&1)*8 + k, valid (<16) for all k in 0..7.
struct shuffle_idx_table {
    signed char t[8][32];
    constexpr shuffle_idx_table() : t() {
        for (int k = 0; k < 8; ++k)
            for (int j = 0; j < 32; ++j)
                t[k][j] = static_cast<signed char>(((j >> 3) & 1) * 8 + k);
    }
};
inline constexpr shuffle_idx_table g_shuffle_idx{};

}  // namespace detail

// ---------------------------------------------------------------------------
// bit-exact AVX2 emulation of vgf2p8affineqb (GFNI)
// ---------------------------------------------------------------------------
// out.byte[i].bit[k] = parity(A.byte[k] & in.byte[i]) ^ b.byte[i].bit[k]
// ~8x16 ops per ymm vs 1 hardware op: correctness-first, optimize at M5
// (all 11 upstream sites have b == 0 and most have a lane-constant A, so a
// constexpr lookup-table specialisation is available later).
inline __m256i gf2p8affine_epi64_epi8(__m256i x, __m256i A, __m256i b) noexcept {
    __m256i out = _mm256_setzero_si256();
    // clang-format off
    const __m256i row0 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[0])));
    const __m256i row1 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[1])));
    const __m256i row2 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[2])));
    const __m256i row3 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[3])));
    const __m256i row4 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[4])));
    const __m256i row5 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[5])));
    const __m256i row6 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[6])));
    const __m256i row7 = _mm256_shuffle_epi8(A, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(detail::g_shuffle_idx.t[7])));
    // clang-format on
    __m256i p;
    p = detail::byte_parity_epi8(_mm256_and_si256(row0, x)); out = _mm256_xor_si256(out, p);
    p = detail::byte_parity_epi8(_mm256_and_si256(row1, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 1));
    p = detail::byte_parity_epi8(_mm256_and_si256(row2, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 2));
    p = detail::byte_parity_epi8(_mm256_and_si256(row3, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 3));
    p = detail::byte_parity_epi8(_mm256_and_si256(row4, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 4));
    p = detail::byte_parity_epi8(_mm256_and_si256(row5, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 5));
    p = detail::byte_parity_epi8(_mm256_and_si256(row6, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 6));
    p = detail::byte_parity_epi8(_mm256_and_si256(row7, x)); out = _mm256_xor_si256(out, _mm256_slli_epi16(p, 7));
    return _mm256_xor_si256(out, b);
}

// Addend-shape helper: upstream call sites pass a literal 0 for the GFNI
// addend. GCC 16 permits scalar->__m256i splat at intrinsic call sites; our
// shim needs the same shape tolerance. A non-zero scalar addend would be
// compiler-defined upstream anyway — all 11 upstream sites pass 0, so byte-splat
// is the only reachable case.
inline __m256i vec32_bcast(__m256i v) noexcept { return v; }
inline __m256i vec32_bcast(int v) noexcept { return _mm256_set1_epi8(static_cast<char>(v)); }
inline __m256i vec32_bcast(long long v) noexcept { return _mm256_set1_epi8(static_cast<char>(v)); }

}  // namespace avx2
}  // namespace dee

// --- shadow the upstream intrinsic names ---------------------------------
// Function-like macros only rewrite call sites (not declarations, which were
// already parsed when immintrin.h was included above).
//
// GCC 16's immintrin.h macro-defines both names unconditionally (aliasing them
// to AVX-512/VL variants that would SIGILL on Zen 3), so undef first.
#ifdef _mm256_dpbusd_epi32
#undef _mm256_dpbusd_epi32
#endif
#ifdef _mm256_gf2p8affine_epi64_epi8
#undef _mm256_gf2p8affine_epi64_epi8
#endif

#define _mm256_dpbusd_epi32(acc, a, b) \
    ::dee::avx2::dpbusd_epi32((acc), (a), (b))
#define _mm256_gf2p8affine_epi64_epi8(x, A, b) \
    ::dee::avx2::gf2p8affine_epi64_epi8((x), (A), ::dee::avx2::vec32_bcast(b))

#endif  // DEE_ISA_COMPAT
#endif  // DEE_ISA_COMPAT_HPP