// Numeric regression tests for the A2-4L / A2-8L quantized GEMV path.
// WHY THIS FILE EXISTS (PM ticket DEE-102):
//   The shipped smoke test covers I/O, file formats and session state, but never checks
//   that the kernels compute the dot products they claim to compute. `ternary_reference.hpp`
//   was included by the kernel header and never used. These tests decode the packed weight
//   tiles *independently* (from the layout documented in kernel_a2_4l_tile256.hpp) and compare
//   the kernel output against a scalar reference built from that decoded representation.
//   A layout/bit-plane/bias regression therefore fails here instead of silently degrading
//   generation quality in a 54 GB model that takes 12 s to load.
//
// Scope: A2-4L and A2-8L GEMV, with and without the FWHT-256 rotation, plus packer SNR bounds
// and thread-count determinism. No model file, no AVX-VNNI required (both kernels are AVX2/F16C).

#include "kernel_a2_4l_tile256.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: REQUIRE failed: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (false)

using namespace n100;

namespace {

// Deterministic pseudo-random N(0,1) generator (Box-Muller over SplitMix64).
struct GaussRng {
    SplitMix64 rng;
    explicit GaussRng(uint64_t seed) : rng(seed) {}
    float next() noexcept {
        const double u1 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
        const double u2 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    void fill(float *dst, std::size_t n) { for (std::size_t i = 0; i < n; ++i) dst[i] = next(); }
};

inline float f16_to_f32(uint16_t h) noexcept { return _cvtsh_ss(h); }

// ---------------------------------------------------------------------------
// Independent decoders. These intentionally re-derive the layout from the format
// comment instead of calling anything in the kernel header.
// ---------------------------------------------------------------------------

// A2-4L: 2 bits per weight, w = alpha[row] * (2*c - 3), c = 2*b1 + b0.
//   tile = [32 B fp16 alpha[16]] [32 pairs x 32 B]
//   pair p: byte r        -> lane0, k = p*8 + 0..3 (lo nibble = b0, hi nibble = b1)
//           byte 16 + r   -> lane1, k = p*8 + 4..7
void decode_a2_4l(const uint8_t *w_base, int M, int K, std::vector<float> &out) {
    out.assign(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), 0.0f);
    const int n_rb = M / 16;
    const int ng = K / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A24LTile256Matrix::TILE_BYTES;
    for (int rb = 0; rb < n_rb; ++rb) {
        for (int g = 0; g < ng; ++g) {
            const uint8_t *tile = w_base + static_cast<std::size_t>(rb) * rb_stride +
                                  static_cast<std::size_t>(g) * A24LTile256Matrix::TILE_BYTES;
            for (int p = 0; p < 32; ++p) {
                const uint8_t *pair = tile + 32 + static_cast<std::size_t>(p) * 32;
                for (int r = 0; r < 16; ++r) {
                    const float alpha = f16_to_f32(*reinterpret_cast<const uint16_t *>(tile + 2 * r));
                    const int row = rb * 16 + r;
                    const int base = g * 256 + p * 8;
                    for (int lane = 0; lane < 2; ++lane) {
                        const uint8_t byte = pair[lane * 16 + r];
                        for (int b = 0; b < 4; ++b) {
                            const int b0 = (byte >> b) & 1;
                            const int b1 = (byte >> (4 + b)) & 1;
                            const int c = 2 * b1 + b0;
                            out[static_cast<std::size_t>(row) * static_cast<std::size_t>(K) + base + lane * 4 + b] =
                                alpha * static_cast<float>(2 * c - 3);
                        }
                    }
                }
            }
        }
    }
}

// A2-8L: 3 bits per weight, w = alpha[row] * (2*c - 7), c = 4*b2 + 2*b1 + b0.
//   tile = [32 B fp16 alpha[16]] [1024 B planes_01] [512 B plane_2]
//   plane_2 pair p: byte r -> (hi nibble = b2 of lane1 k, lo nibble = b2 of lane0 k)
void decode_a2_8l(const uint8_t *w_base, int M, int K, std::vector<float> &out) {
    out.assign(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), 0.0f);
    const int n_rb = M / 16;
    const int ng = K / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A28LTile256Matrix::TILE_BYTES;
    for (int rb = 0; rb < n_rb; ++rb) {
        for (int g = 0; g < ng; ++g) {
            const uint8_t *tile = w_base + static_cast<std::size_t>(rb) * rb_stride +
                                  static_cast<std::size_t>(g) * A28LTile256Matrix::TILE_BYTES;
            const uint8_t *p01_base = tile + 32;
            const uint8_t *p2_base = tile + 32 + 1024;
            for (int p = 0; p < 32; ++p) {
                const uint8_t *p01 = p01_base + static_cast<std::size_t>(p) * 32;
                const uint8_t *p2 = p2_base + static_cast<std::size_t>(p) * 16;
                for (int r = 0; r < 16; ++r) {
                    const float alpha = f16_to_f32(*reinterpret_cast<const uint16_t *>(tile + 2 * r));
                    const int row = rb * 16 + r;
                    const int base = g * 256 + p * 8;
                    const uint8_t b2_pair = p2[r];
                    for (int lane = 0; lane < 2; ++lane) {
                        const uint8_t byte = p01[lane * 16 + r];
                        const uint8_t b2_bits = static_cast<uint8_t>((b2_pair >> (4 * lane)) & 0x0F);
                        for (int b = 0; b < 4; ++b) {
                            const int b0 = (byte >> b) & 1;
                            const int b1 = (byte >> (4 + b)) & 1;
                            const int b2 = (b2_bits >> b) & 1;
                            const int c = 4 * b2 + 2 * b1 + b0;
                            out[static_cast<std::size_t>(row) * static_cast<std::size_t>(K) + base + lane * 4 + b] =
                                alpha * static_cast<float>(2 * c - 7);
                        }
                    }
                }
            }
        }
    }
}

// Activation exactly as prepare_a2_4l_tile256_act produces it: optional Rademacher + FWHT-256
// rotation, then per-256-group int8 with scale = amax / 31 (clamped to +-31).
void reference_activation(const float *x, int K, bool use_fwht, uint64_t seed,
                          std::vector<float> &xq_scaled) {
    const int ng = K / 256;
    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, seed);
    xq_scaled.assign(static_cast<std::size_t>(K), 0.0f);
    alignas(32) float buf[256];
    for (int g = 0; g < ng; ++g) {
        if (use_fwht) {
            for (int i = 0; i < 256; ++i) buf[i] = x[g * 256 + i] * rademacher[i];
            fwht256_inplace(buf);
        } else {
            for (int i = 0; i < 256; ++i) buf[i] = x[g * 256 + i];
        }
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(buf[i]));
        const float sc = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (31.0f / amax) : 0.0f;
        for (int i = 0; i < 256; ++i) {
            int v = static_cast<int>(std::lrintf(buf[i] * inv));
            v = std::clamp(v, -31, 31);
            xq_scaled[g * 256 + i] = static_cast<float>(v) * sc;
        }
    }
}

// y_ref[m] = sum_k W_hat[m][k] * xq_scaled[k]; error normalised by sum|term| (stable under cancellation).
double rel_error_vs_reference(const std::vector<float> &y, const std::vector<float> &w_hat,
                              const std::vector<float> &xq, int M, int K) {
    double worst = 0.0;
    for (int m = 0; m < M; ++m) {
        double acc = 0.0, mag = 0.0;
        for (int k = 0; k < K; ++k) {
            const double term = static_cast<double>(w_hat[static_cast<std::size_t>(m) * K + k]) *
                                static_cast<double>(xq[static_cast<std::size_t>(k)]);
            acc += term;
            mag += std::fabs(term);
        }
        const double err = std::fabs(acc - static_cast<double>(y[static_cast<std::size_t>(m)]));
        worst = std::max(worst, err / std::max(mag, 1e-9));
    }
    return worst;
}

double weight_snr_db(const std::vector<float> &w, const std::vector<float> &w_hat) {
    double sig = 0.0, err = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        sig += static_cast<double>(w[i]) * w[i];
        const double d = static_cast<double>(w[i]) - static_cast<double>(w_hat[i]);
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-30));
}

// ---------------------------------------------------------------------------

void test_fwht_is_orthogonal_involution() {
    GaussRng rng(0xA24);
    alignas(32) float v[256], orig[256];
    rng.fill(v, 256);
    for (int i = 0; i < 256; ++i) orig[i] = v[i];
    fwht256_inplace(v);
    double energy = 0.0;
    for (int i = 0; i < 256; ++i) energy += static_cast<double>(v[i]) * v[i];
    double ref = 0.0;
    for (int i = 0; i < 256; ++i) ref += static_cast<double>(orig[i]) * orig[i];
    // H/sqrt(256) must be orthogonal: energy is preserved.
    REQUIRE(std::fabs(energy - ref) / ref < 1e-4);
    fwht256_inplace(v);
    for (int i = 0; i < 256; ++i) REQUIRE(std::fabs(v[i] - orig[i]) < 1e-4f);
    std::printf("  [ok] FWHT-256 orthogonal involution (energy preserved to %.2e rel)\n",
                std::fabs(energy - ref) / ref);
}

void test_a2_4l_gemv_matches_decoded_reference(bool use_fwht) {
    constexpr int M = 64, K = 2048;
    const uint64_t seed = 0x4C4CULL;
    GaussRng rng(0x1234);
    std::vector<float> W(static_cast<std::size_t>(M) * K), x(K);
    rng.fill(W.data(), W.size());
    rng.fill(x.data(), x.size());

    A24LTile256Matrix Wp = pack_a2_4l_tile256_from_f32(W.data(), M, K, use_fwht, seed, 2);
    A24LTile256Activation act;
    prepare_a2_4l_tile256_act(x.data(), K, use_fwht, seed, act);

    std::vector<float> w_hat, xq;
    decode_a2_4l(Wp.data.data(), M, K, w_hat);
    reference_activation(x.data(), K, use_fwht, seed, xq);

    std::vector<float> y(static_cast<std::size_t>(M), 0.0f);
    gemv_a2_4l_tile256(Wp, act, y.data(), 2);

    const double rel = rel_error_vs_reference(y, w_hat, xq, M, K);
    REQUIRE(rel < 1e-4);
    std::printf("  [ok] A2-4L GEMV vs decoded reference: max rel err %.2e (fwht=%d)\n", rel, use_fwht ? 1 : 0);
}

void test_a2_8l_gemv_matches_decoded_reference(bool use_fwht) {
    constexpr int M = 64, K = 2048;
    const uint64_t seed = 0x8C8CULL;
    GaussRng rng(0x5678);
    std::vector<float> W(static_cast<std::size_t>(M) * K), x(K);
    rng.fill(W.data(), W.size());
    rng.fill(x.data(), x.size());

    A28LTile256Matrix Wp = pack_a2_8l_tile256_from_f32(W.data(), M, K, use_fwht, seed, 2);
    A24LTile256Activation act;
    prepare_a2_4l_tile256_act(x.data(), K, use_fwht, seed, act);

    std::vector<float> w_hat, xq;
    decode_a2_8l(Wp.data.data(), M, K, w_hat);
    reference_activation(x.data(), K, use_fwht, seed, xq);

    std::vector<float> y(static_cast<std::size_t>(M), 0.0f);
    gemv_a2_8l_tile256(Wp, act, y.data(), 2);

    const double rel = rel_error_vs_reference(y, w_hat, xq, M, K);
    REQUIRE(rel < 1e-4);
    std::printf("  [ok] A2-8L GEMV vs decoded reference: max rel err %.2e (fwht=%d)\n", rel, use_fwht ? 1 : 0);
}

void test_activation_bias_encoding() {
    // x_bias[g] = 192*256 + 3*x_sum[g] is the whole trick that lets the kernel replace the
    // "+3 per weight" term without extra arithmetic. If this drifts, every kernel silently
    // gains a constant offset proportional to sum(x) - i.e. wrong logits, plausible text.
    constexpr int K = 1024;
    GaussRng rng(0x9ABC);
    std::vector<float> x(K);
    rng.fill(x.data(), x.size());
    A24LTile256Activation act;
    prepare_a2_4l_tile256_act(x.data(), K, false, 0, act, nullptr);
    std::vector<float> xq;
    reference_activation(x.data(), K, false, 0, xq);
    for (int g = 0; g < K / 256; ++g) {
        int32_t xsum = 0;
        for (int i = 0; i < 256; ++i) xsum += static_cast<int32_t>(std::lrint(xq[g * 256 + i] / act.x_scale[g]));
        REQUIRE(act.x_bias[g] == 192 * 256 + 3 * xsum);
    }
    std::printf("  [ok] activation bias = 192*256 + 3*sum(x_q) for %d groups\n", K / 256);
}

void test_gemv_thread_determinism() {
    constexpr int M = 128, K = 1024;
    GaussRng rng(0xDEAD);
    std::vector<float> W(static_cast<std::size_t>(M) * K), x(K);
    rng.fill(W.data(), W.size());
    rng.fill(x.data(), x.size());
    A28LTile256Matrix Wp = pack_a2_8l_tile256_from_f32(W.data(), M, K, true, 7, 2);
    A24LTile256Activation act;
    prepare_a2_4l_tile256_act(x.data(), K, true, 7, act);
    std::vector<float> y1(M), y4(M);
    gemv_a2_8l_tile256(Wp, act, y1.data(), 1);
    gemv_a2_8l_tile256(Wp, act, y4.data(), 4);
    for (int m = 0; m < M; ++m) REQUIRE(y1[static_cast<std::size_t>(m)] == y4[static_cast<std::size_t>(m)]);
    std::printf("  [ok] GEMV output identical for 1 and 4 threads (bit-exact)\n");
}

void test_packer_snr_bounds() {
    // Regression guard on quantizer quality. Independent NumPy simulation of the same
    // algorithm on N(0,1) weights gives 9.26 dB (4 levels) and 14.28 dB (8 levels).
    constexpr int M = 64, K = 2048;
    GaussRng rng(0x5EED);
    std::vector<float> W(static_cast<std::size_t>(M) * K);
    rng.fill(W.data(), W.size());

    std::vector<float> w4, w8;
    A24LTile256Matrix W4 = pack_a2_4l_tile256_from_f32(W.data(), M, K, false, 0, 2);
    A28LTile256Matrix W8 = pack_a2_8l_tile256_from_f32(W.data(), M, K, false, 0, 2);
    decode_a2_4l(W4.data.data(), M, K, w4);
    decode_a2_8l(W8.data.data(), M, K, w8);

    const double snr4 = weight_snr_db(W, w4);
    const double snr8 = weight_snr_db(W, w8);
    std::printf("  [ok] packer SNR: A2-4L %.2f dB (expect 8-11), A2-8L %.2f dB (expect 12.5-16.5)\n", snr4, snr8);
    REQUIRE(snr4 > 8.0 && snr4 < 11.0);
    REQUIRE(snr8 > 12.5 && snr8 < 16.5);
    REQUIRE(snr8 > snr4 + 3.0);
}

} // namespace

int main() {
    std::printf("[kernel-numeric] A2-4L / A2-8L correctness and packer quality\n");
    test_fwht_is_orthogonal_involution();
    test_activation_bias_encoding();
    test_a2_4l_gemv_matches_decoded_reference(false);
    test_a2_4l_gemv_matches_decoded_reference(true);
    test_a2_8l_gemv_matches_decoded_reference(false);
    test_a2_8l_gemv_matches_decoded_reference(true);
    test_gemv_thread_determinism();
    test_packer_snr_bounds();
    std::printf("[kernel-numeric] ALL PASS\n");
    return 0;
}
