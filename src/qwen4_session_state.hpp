#pragma once
// Wave 11A: Bit-Exact Persistent Session Snapshot (.n100state) for Qwen4-35B-A3B on NVMe
// Saves/restores 30L DeltaNet FP16 + 10L QSA INT8 KV (active [0..pos) only!) + PLE conv + token_history
// + blk.40 MTP KV + optional DFlash2 ring KV in < 0.5 s (replacing 15-50 min of 8K-32K prefill!).

#include "qwen4_moe_runtime.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <string>

namespace n100 {

struct __attribute__((packed)) Qwen4SessionHeader {
    uint32_t magic;              // 0x31545351 ("QST1")
    uint32_t version;            // 2
    uint32_t pos;                // Active sequence position (tokens in KV/history)
    uint32_t vocab_size;
    uint32_t n_gqa;              // 10
    uint32_t n_dn;               // 30
    uint32_t has_last_trunk_h;
    uint32_t has_mtp;
    uint32_t mtp_kv_valid_start;
    uint32_t has_dflash2;
    uint32_t dflash2_kv_len;
    uint32_t ple_conv_elems;
    uint32_t dn_state_elems;
    uint32_t dn_conv_elems;
    uint32_t tok_hist_elems;
    uint32_t reserved;
    uint64_t model_fingerprint;
    uint64_t payload_checksum;
};

// Conservative local identity: a copied/replaced artifact invalidates snapshots.
// Uses metadata from the open files, not a scan of tens of GiB of weights.
inline uint64_t qwen4_session_fingerprint(const Qwen4MoeRuntime &rt) {
    uint64_t h = 14695981039346656037ULL;
    auto add = [&](const auto &v) { h = fnv1a_update(h, &v, sizeof(v)); };
    auto artifact = [&](int fd) {
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) != 0) return false;
        add(st.st_dev); add(st.st_ino); add(st.st_size);
        add(st.st_mtim.tv_sec); add(st.st_mtim.tv_nsec);
        add(st.st_ctim.tv_sec); add(st.st_ctim.tv_nsec);
        return true;
    };
    if (!rt.gguf_ptr || !artifact(rt.gguf_ptr->fd)) return 0;
    add(rt.mode); add(rt.vocab_size);
    if (rt.mode == Qwen4RunMode::SSD_CACHE && !artifact(rt.cache.mmap_fd)) return 0;
    add(rt.engram_enabled);
    if (rt.engram_enabled && !artifact(rt.engram_io.direct_fd)) return 0;
    add(rt.user_engram_enabled);
    if (rt.user_engram_enabled) {
        add(rt.user_engram_io.max_gate);
        if (!artifact(rt.user_engram_io.direct_fd)) return 0;
    }
    add(rt.use_q4_hc); add(rt.use_exact_q8_hc);
    add(rt.use_igpu_prefill); add(rt.use_igpu_decode);
    add(rt.moe_top_p); add(rt.moe_min_k);
    add(rt.engram_prune); add(rt.engram_prune_alpha);
    add(rt.engram_prune_cold_ratio); add(rt.engram_prune_hot_ratio); add(rt.engram_prune_min_k);
    add(rt.mtp.loaded); add(rt.mtp_pos_offset);
    add(rt.dflash2.loaded); add(rt.dflash_hook_mode);
    if (rt.dflash2.loaded && !artifact(rt.dflash2.artifact_fd())) return 0;
    return h;
}

inline std::string resolve_session_state_path(const std::string &arg, bool restrict_to_dir = false) {
    if (arg.empty()) return "";
    if (!restrict_to_dir && (arg.find('/') != std::string::npos || arg.find('\\') != std::string::npos)) {
        return arg;
    }
    const char *home = std::getenv("HOME");
    std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-sessions")
                                     : std::filesystem::path("/tmp/n100-sessions");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string fname = restrict_to_dir ? std::filesystem::path(arg).filename().string() : arg;
    if (fname.empty() || fname == "." || fname == ".." || fname.find('/') != std::string::npos || fname.find('\\') != std::string::npos) {
        return "";
    }
    if (fname.size() < 10 || fname.substr(fname.size() - 10) != ".n100state") fname += ".n100state";
    return (dir / fname).string();
}

inline bool save_qwen4_session_state(
    const Qwen4MoeRuntime &rt, int cur_pos, const std::string &path,
    std::size_t *bytes_written_out = nullptr, std::string *err_out = nullptr) {
    if (path.empty() || cur_pos < 0 || cur_pos > rt.max_seq_len ||
        (rt.dflash2.loaded && (rt.dflash2.kv_len < 0 || rt.dflash2.kv_len > cur_pos)) ||
        (rt.mtp.loaded && (rt.mtp.kv_valid_start < 0 || rt.mtp.kv_valid_start > cur_pos))) {
        if (err_out) *err_out = "Invalid session position";
        return false;
    }
    const auto fingerprint = qwen4_session_fingerprint(rt);
    if (!fingerprint) {
        if (err_out) *err_out = "Cannot identify session model artifacts";
        return false;
    }
    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (err_out) *err_out = "Cannot open file for writing: " + tmp_path;
        return false;
    }

    uint64_t checksum = 14695981039346656037ULL;
    auto write_raw = [&](const void *p, std::size_t nb) -> bool {
        if (nb == 0) return true;
        checksum = fnv1a_update(checksum, p, nb);
        f.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(nb));
        return static_cast<bool>(f);
    };

    const int n_gqa = static_cast<int>(rt.k_cache.size());
    const int n_blocks = (cur_pos + Qwen4MoeRuntime::QSA_KPOOL - 1) / Qwen4MoeRuntime::QSA_KPOOL;
    const uint32_t tok_n = static_cast<uint32_t>(std::min<std::size_t>(rt.token_history.size(), static_cast<std::size_t>(cur_pos)));

    Qwen4SessionHeader hdr{};
    hdr.magic              = 0x31545351U; // "QST1"
    hdr.version            = 2U;
    hdr.model_fingerprint  = fingerprint;
    hdr.pos                = static_cast<uint32_t>(cur_pos);
    hdr.vocab_size         = static_cast<uint32_t>(rt.vocab_size);
    hdr.n_gqa              = static_cast<uint32_t>(n_gqa);
    hdr.n_dn               = 30U;
    hdr.has_last_trunk_h   = rt.has_last_trunk_h ? 1U : 0U;
    hdr.has_mtp            = rt.mtp.loaded ? 1U : 0U;
    hdr.mtp_kv_valid_start = hdr.has_mtp ? static_cast<uint32_t>(rt.mtp.kv_valid_start) : 0U;
    hdr.has_dflash2        = rt.dflash2.loaded ? 1U : 0U;
    hdr.dflash2_kv_len     = hdr.has_dflash2 ? static_cast<uint32_t>(rt.dflash2.kv_len) : 0U;
    hdr.ple_conv_elems     = static_cast<uint32_t>(rt.ple_conv_state.size());
    hdr.dn_state_elems     = static_cast<uint32_t>(rt.dn_state.size());
    hdr.dn_conv_elems      = static_cast<uint32_t>(rt.dn_conv_state.size());
    hdr.tok_hist_elems     = tok_n;

    f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    bool ok = static_cast<bool>(f);
    ok = ok && write_raw(rt.dn_state.data(), rt.dn_state.byte_size());
    ok = ok && write_raw(rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
    ok = ok && write_raw(rt.ple_conv_state.data(), rt.ple_conv_state.size() * sizeof(float));
    if (hdr.has_last_trunk_h) {
        ok = ok && write_raw(rt.last_trunk_h.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
    }
    ok = ok && write_raw(rt.token_history.data(), static_cast<std::size_t>(tok_n) * sizeof(int32_t));

    // Active [0..cur_pos) INT8 KV + FP16 scales + 8-slot idx_k_raw + FP16 idx_k_pool for each trunk QSA layer
    const std::size_t kv_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * Qwen4MoeRuntime::GQA_HDIM;
    const std::size_t sc_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * sizeof(uint16_t);
    const std::size_t raw_bytes  = 8ULL * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(float);
    const std::size_t pool_bytes = static_cast<std::size_t>(n_blocks) * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(uint16_t);
    for (int gi = 0; ok && gi < n_gqa; ++gi) {
        ok = ok && write_raw(rt.k_cache[static_cast<std::size_t>(gi)].data(), kv_bytes);
        ok = ok && write_raw(rt.v_cache[static_cast<std::size_t>(gi)].data(), kv_bytes);
        ok = ok && write_raw(rt.k_scale[static_cast<std::size_t>(gi)].data(), sc_bytes);
        ok = ok && write_raw(rt.v_scale[static_cast<std::size_t>(gi)].data(), sc_bytes);
        ok = ok && write_raw(rt.idx_k_raw[static_cast<std::size_t>(gi)].data(), raw_bytes);
        ok = ok && write_raw(rt.idx_k_pool[static_cast<std::size_t>(gi)].data(), pool_bytes);
    }

    // Optional blk.40 MTP INT8 KV + indexer + last_h_out
    if (ok && hdr.has_mtp) {
        ok = ok && write_raw(rt.mtp.k_cache.data(), kv_bytes);
        ok = ok && write_raw(rt.mtp.v_cache.data(), kv_bytes);
        ok = ok && write_raw(rt.mtp.k_scale.data(), sc_bytes);
        ok = ok && write_raw(rt.mtp.v_scale.data(), sc_bytes);
        ok = ok && write_raw(rt.mtp.idx_k_raw.data(), raw_bytes);
        ok = ok && write_raw(rt.mtp.idx_k_pool.data(), pool_bytes);
        ok = ok && write_raw(rt.mtp.last_h_out.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
    }

    // Optional DFlash2 5-layer ring KV
    if (ok && hdr.has_dflash2) {
        for (int l = 0; ok && l < rt.dflash2.L; ++l) {
            const auto &kr = rt.dflash2.k_ring[static_cast<std::size_t>(l)];
            const auto &vr = rt.dflash2.v_ring[static_cast<std::size_t>(l)];
            ok = ok && write_raw(kr.data(), kr.size() * sizeof(uint16_t));
            ok = ok && write_raw(vr.data(), vr.size() * sizeof(uint16_t));
        }
    }

    const std::size_t total_b = ok ? static_cast<std::size_t>(f.tellp()) : 0;
    if (ok) {
        hdr.payload_checksum = checksum;
        f.seekp(0);
        f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        ok = static_cast<bool>(f);
    }
    f.close();
    if (!ok || !f) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        if (err_out) *err_out = "Write error while saving session state";
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        if (err_out) *err_out = "Rename failed: " + ec.message();
        return false;
    }
    if (bytes_written_out) *bytes_written_out = total_b;
    return true;
}

inline bool load_qwen4_session_state(
    Qwen4MoeRuntime &rt, const std::string &path, int &out_pos,
    std::size_t *bytes_read_out = nullptr, std::string *err_out = nullptr) {
    if (path.empty()) {
        if (err_out) *err_out = "Invalid empty session path";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "Cannot open session state: " + path;
        return false;
    }
    auto read_raw = [&](void *p, std::size_t nb) -> bool {
        if (nb == 0) return true;
        f.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(nb));
        return static_cast<bool>(f);
    };

    Qwen4SessionHeader hdr{};
    if (!read_raw(&hdr, sizeof(hdr))) {
        if (err_out) *err_out = "Truncated session header";
        return false;
    }
    if (hdr.magic != 0x31545351U || hdr.version != 2U) {
        if (err_out) *err_out = "Invalid session magic/version";
        return false;
    }
    if (!hdr.model_fingerprint || hdr.model_fingerprint != qwen4_session_fingerprint(rt) ||
        hdr.vocab_size != static_cast<uint32_t>(rt.vocab_size) || hdr.n_dn != 30U ||
        hdr.has_last_trunk_h > 1U || hdr.has_mtp != static_cast<uint32_t>(rt.mtp.loaded) ||
        hdr.has_dflash2 != static_cast<uint32_t>(rt.dflash2.loaded) ||
        hdr.dflash2_kv_len > hdr.pos) {
        if (err_out) *err_out = "Session model/configuration mismatch";
        return false;
    }
    if (rt.max_seq_len < 0 ||
        hdr.pos > static_cast<uint32_t>(rt.max_seq_len) ||
        hdr.tok_hist_elems > hdr.pos ||
        hdr.mtp_kv_valid_start > hdr.pos) {
        if (err_out) *err_out = "Invalid session header bounds (pos=" + std::to_string(hdr.pos) + ", max_seq=" + std::to_string(rt.max_seq_len) + ")";
        return false;
    }
    if (hdr.dn_state_elems != rt.dn_state.size() || hdr.dn_conv_elems != rt.dn_conv_state.size() ||
        hdr.ple_conv_elems != rt.ple_conv_state.size() || hdr.n_gqa != rt.k_cache.size()) {
        if (err_out) *err_out = "Model geometry mismatch between runtime and saved session";
        return false;
    }

    // Record destination spans, but do not mutate the runtime until the
    // complete payload has been read and validated.
    struct Segment { void *dest; std::size_t size; };
    std::vector<Segment> segments;
    std::size_t expected = 0;
    auto stage = [&](void *p, std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() - expected || (n && !p)) return false;
        segments.push_back({p, n});
        expected += n;
        return true;
    };
    std::vector<int32_t> history(hdr.tok_hist_elems);
    bool ok = stage(rt.dn_state.data(), rt.dn_state.byte_size()) &&
              stage(rt.dn_conv_state.data(), rt.dn_conv_state.byte_size()) &&
              stage(rt.ple_conv_state.data(), rt.ple_conv_state.size() * sizeof(float));
    if (hdr.has_last_trunk_h) {
        ok = ok && stage(rt.last_trunk_h.data(), Qwen4MoeRuntime::HC_DIM * sizeof(float));
    }
    ok = ok && stage(history.data(), history.size() * sizeof(int32_t));

    const int cur_pos = static_cast<int>(hdr.pos);
    const int n_blocks = (cur_pos + Qwen4MoeRuntime::QSA_KPOOL - 1) / Qwen4MoeRuntime::QSA_KPOOL;
    const std::size_t kv_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * Qwen4MoeRuntime::GQA_HDIM;
    const std::size_t sc_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * sizeof(uint16_t);
    const std::size_t raw_bytes  = 8ULL * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(float);
    const std::size_t pool_bytes = static_cast<std::size_t>(n_blocks) * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(uint16_t);

    auto stage_array = [&](auto &array, std::size_t bytes) {
        return bytes <= array.size() * sizeof(*array.data()) && stage(array.data(), bytes);
    };
    if (rt.v_cache.size() != hdr.n_gqa || rt.k_scale.size() != hdr.n_gqa ||
        rt.v_scale.size() != hdr.n_gqa || rt.idx_k_raw.size() != hdr.n_gqa ||
        rt.idx_k_pool.size() != hdr.n_gqa) ok = false;
    for (uint32_t gi = 0; ok && gi < hdr.n_gqa; ++gi) {
        ok = stage_array(rt.k_cache[gi], kv_bytes) && stage_array(rt.v_cache[gi], kv_bytes) &&
             stage_array(rt.k_scale[gi], sc_bytes) && stage_array(rt.v_scale[gi], sc_bytes) &&
             stage_array(rt.idx_k_raw[gi], raw_bytes) && stage_array(rt.idx_k_pool[gi], pool_bytes);
    }
    if (ok && hdr.has_mtp) {
        ok = stage_array(rt.mtp.k_cache, kv_bytes) && stage_array(rt.mtp.v_cache, kv_bytes) &&
             stage_array(rt.mtp.k_scale, sc_bytes) && stage_array(rt.mtp.v_scale, sc_bytes) &&
             stage_array(rt.mtp.idx_k_raw, raw_bytes) && stage_array(rt.mtp.idx_k_pool, pool_bytes) &&
             stage_array(rt.mtp.last_h_out, Qwen4MoeRuntime::HC_DIM * sizeof(float));
    }
    if (ok && hdr.has_dflash2) {
        for (int l = 0; ok && l < rt.dflash2.L; ++l) {
            auto &kr = rt.dflash2.k_ring[static_cast<std::size_t>(l)];
            auto &vr = rt.dflash2.v_ring[static_cast<std::size_t>(l)];
            ok = stage(kr.data(), kr.size() * sizeof(uint16_t)) &&
                 stage(vr.data(), vr.size() * sizeof(uint16_t));
        }
    }
    f.seekg(0, std::ios::end);
    const auto end = f.tellg();
    if (!ok || end < static_cast<std::streamoff>(sizeof(hdr)) ||
        static_cast<uint64_t>(end - static_cast<std::streamoff>(sizeof(hdr))) != expected ||
        expected > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        if (err_out) *err_out = "Invalid session payload length";
        return false;
    }
    f.seekg(sizeof(hdr));
    std::vector<uint8_t> payload(expected);
    if (!f || !read_raw(payload.data(), payload.size()) || f.peek() != std::char_traits<char>::eof() ||
        f.bad() || fnv1a_update(14695981039346656037ULL, payload.data(), payload.size()) != hdr.payload_checksum) {
        if (err_out) *err_out = "Truncated or corrupted session payload: " + path;
        return false;
    }
    rt.reset_state();
    std::size_t offset = 0;
    for (const auto &seg : segments) {
        if (seg.size) std::memcpy(seg.dest, payload.data() + offset, seg.size);
        offset += seg.size;
    }
    rt.has_last_trunk_h = hdr.has_last_trunk_h != 0;
    rt.token_history.swap(history);
    if (hdr.has_mtp) rt.mtp.kv_valid_start = static_cast<int>(hdr.mtp_kv_valid_start);
    if (hdr.has_dflash2) rt.dflash2.kv_len = static_cast<int>(hdr.dflash2_kv_len);
    out_pos = cur_pos;
    if (bytes_read_out) *bytes_read_out = sizeof(hdr) + payload.size();
    return true;
}

} // namespace n100
