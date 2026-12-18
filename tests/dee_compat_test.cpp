// dee_compat_test.cpp — differential bit-exactness test for the Zen 3 ISA shims.
//
// We cannot run real AVX-VNNI/GFNI hardware here, so correctness is established
// against independent scalar reference implementations (double-entry checking),
// including edge bytes and int32 wraparound. Upstream's own bit-exact smoke
// tests are the M2 integration gate.
//
// Build:  g++ -O2 -std=c++20 -march=znver3 -Isrc -DDEE_ISA_COMPAT=1
//             -include src/dee_isa_compat.hpp tests/dee_compat_test.cpp
//             -o build/dee_compat_test
// Run:    ./build/dee_compat_test

#include <cstdint>
#include <cstdio>

#include "dee_isa_compat.hpp"

// Without -DDEE_ISA_COMPAT=1 this test exercises the REAL hardware intrinsics
// (AVX-VNNI/GFNI) against the same scalar references — i.e. on a Gracemont/Zen 5
// machine it is the cross-check that PROVES the shim bit-exactness claim; here
// it always runs the shim path.

namespace {

inline uint64_t next_rand(uint64_t& s) {  // xorshift64*
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

inline uint8_t edge_byte(uint64_t t) {
    static const uint8_t e[8] = {0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF, 0x02, 0x40};
    return e[t & 7u];
}

// --- scalar references -----------------------------------------------------
inline uint32_t dpbusd_ref_lane(const uint8_t* a, const uint8_t* b, uint32_t acc) {
    int32_t s = static_cast<int32_t>(acc);  // deliberate wraparound arithmetic
    for (int j = 0; j < 4; ++j) s += static_cast<int32_t>(static_cast<int8_t>(b[j])) * static_cast<int32_t>(a[j]);
    return static_cast<uint32_t>(s);
}

inline uint8_t parity8(uint8_t v) {
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    return static_cast<uint8_t>(v & 1u);
}

inline uint8_t gfni_ref_byte(uint8_t x, const uint8_t* A, uint8_t b) {
    uint8_t out = 0;
    for (int k = 0; k < 8; ++k)
        if (parity8(static_cast<uint8_t>(A[k] & x))) out |= static_cast<uint8_t>(1u << k);
    return static_cast<uint8_t>(out ^ b);
}

constexpr long kTrialsDp = 20'000'000;
constexpr long kTrialsGf = 20'000'000;

}  // namespace

int main() {
    uint64_t s = 0x243F6A8885A308D3ULL;

    // ---- vpdpbusd emulation vs scalar reference ---------------------------
    for (long t = 0; t < kTrialsDp; ++t) {
        uint8_t ab[32], bb[32];
        uint32_t accb[8];
        for (int i = 0; i < 32; ++i) {
            if ((t & 0x3F) == 0) {  // hammer edge bytes every 64th trial
                ab[i] = edge_byte(static_cast<uint64_t>(i) + t);
                bb[i] = edge_byte(static_cast<uint64_t>(i) * 3 + t);
            } else {
                ab[i] = static_cast<uint8_t>(next_rand(s));
                bb[i] = static_cast<uint8_t>(next_rand(s));
            }
        }
        for (int i = 0; i < 8; ++i) accb[i] = static_cast<uint32_t>(next_rand(s));
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bb));
        const __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(accb));
        uint32_t got[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(got), _mm256_dpbusd_epi32(acc, a, b));
        for (int lane = 0; lane < 8; ++lane) {
            const uint32_t ref = dpbusd_ref_lane(ab + lane * 4, bb + lane * 4, accb[lane]);
            if (got[lane] != ref) {
                std::printf("MISMATCH dpbusd trial %ld lane %d: got %u want %u\n", t, lane, got[lane], ref);
                return 1;
            }
        }
    }
    std::printf("dpbusd:        %10ld trials OK (incl. 0x00/0x01/0x7F/0x80/0xFE/0xFF edge bytes)\n", kTrialsDp);

    // ---- vgf2p8affineqb emulation vs scalar reference ---------------------
    // The real GFNI intrinsic takes the addend as an imm8 (broadcast to all
    // bytes), and GCC requires it to be a constant — so the test alternates
    // between two constant addends: 0 (all 11 upstream call sites pass 0) and
    // 0x5A (arbitrary). That keeps this test compiling on the default
    // gracemont path too, where it checks REAL hardware against the same
    // scalar references.
    for (long t = 0; t < kTrialsGf; ++t) {
        uint8_t xb[32], Ab[32];
        for (int i = 0; i < 32; ++i) {
            if ((t & 0x3F) == 0) {
                xb[i] = edge_byte(static_cast<uint64_t>(i) + t * 5);
            } else {
                xb[i] = static_cast<uint8_t>(next_rand(s));
            }
            Ab[i] = static_cast<uint8_t>(next_rand(s));
        }
        const uint8_t imm = (t & 1) ? 0x5Au : 0x00u;
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
        const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Ab));
        uint8_t got[32];
        if (imm) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(got), _mm256_gf2p8affine_epi64_epi8(x, A, 0x5A));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(got), _mm256_gf2p8affine_epi64_epi8(x, A, 0));
        }
        for (int q = 0; q < 4; ++q) {
            const uint8_t* Aq = Ab + q * 8;
            for (int i = 0; i < 8; ++i) {
                const uint8_t ref = gfni_ref_byte(xb[q * 8 + i], Aq, imm);
                if (got[q * 8 + i] != ref) {
                    std::printf("MISMATCH gfni trial %ld q %d byte %d: got %02x want %02x\n",
                                t, q, i, got[q * 8 + i], ref);
                    return 1;
                }
            }
        }
    }
    std::printf("gf2p8affine:   %10ld trials OK (per-byte GF(2) affine, per-qword matrices)\n", kTrialsGf);

    std::printf("ALL PASS — shims are bit-exact against scalar reference\n");
    return 0;
}