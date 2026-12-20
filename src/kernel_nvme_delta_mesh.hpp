#pragma once

#include "kernel_binary_plane_l1_lut.hpp"
#include "kernel_tans_gfni.hpp"
#include "memory_allocator.hpp"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace n100 {

// ============================================================================
// NVMe Delta-Mesh Async O_DIRECT I/O Engine
// Automatically uses native Linux io_uring (qd=6) on host kernel, or falls back
// cleanly to a persistent 6-worker pread + O_DIRECT pool inside seccomp sandbox.
// Uses qd=6 (sweet spot from Etap 0 where TWSC NVMe hits 0.809 GB/s without collapse).
// ============================================================================
struct IoReadReq {
    uint64_t file_offset;
    void *dst_aligned;
    std::size_t bytes;
};

class DeltaIoEngine {
public:
    bool using_io_uring = false;

    explicit DeltaIoEngine(int fd, int qd = 6, bool allow_io_uring = true) : fd_(fd), qd_(qd) {
        if (allow_io_uring && init_io_uring(static_cast<unsigned>(qd * 2))) {
            using_io_uring = true;
        } else {
            using_io_uring = false;
            if (qd_ > 8) qd_ = 8;
            workers_.reserve(static_cast<std::size_t>(qd_));
            for (int i = 0; i < qd_; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
    }

    ~DeltaIoEngine() noexcept {
        // wait_batch() latches ring failures by throwing (an incomplete read must never be
        // consumed silently), but a destructor is implicitly noexcept, so an exception here
        // would be std::terminate() -> SIGABRT instead of the clean error the caller already
        // got from wait_batch_checked(). Draining is therefore best-effort only.
        try { (void) wait_batch(); } catch (...) {}
        if (using_io_uring) {
            destroy_io_uring();
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            for (auto &t : workers_) {
                if (t.joinable()) t.join();
            }
        }
    }

    DeltaIoEngine(const DeltaIoEngine &) = delete;
    DeltaIoEngine &operator=(const DeltaIoEngine &) = delete;

    // Launches an asynchronous batch of O_DIRECT reads (overlaps with CPU compute!)
    // Wave 9.3: Zero-thread true-async io_uring fast path when reqs.size() <= sq_entries_
    // (eliminates per-layer/per-token std::thread clone() + join() overhead!).
    void submit_batch(const std::vector<IoReadReq> &reqs) {
        wait_batch_checked();
        if (reqs.empty()) return;
        if (using_io_uring) {
            if (uring_broken_) throw std::runtime_error("io_uring engine failed permanently; restart the process");
            if (reqs.size() <= sq_entries_) {
                submit_inline(reqs);
            } else {
                uring_thread_ = std::thread([this, reqs]() { run_uring_batch(reqs); });
                uring_active_ = true;
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                owned_reqs_ = reqs;
                next_idx_.store(0, std::memory_order_relaxed);
                active_workers_ = qd_;
                batch_gen_++;
            }
            cv_.notify_all();
        }
    }

    [[nodiscard]] bool wait_batch() {
        if (using_io_uring) {
            if (uring_active_) {
                // The worker thread drives the ring; it must finish before we retire the batch.
                if (uring_thread_.joinable()) uring_thread_.join();
                uring_active_ = false;
                if (uring_broken_) throw std::runtime_error("io_uring batch failed; refusing to use incomplete data");
                return !batch_failed_.exchange(false, std::memory_order_relaxed);
            }
            drain_cq();
            if (uring_broken_) throw std::runtime_error("io_uring batch failed; refusing to use incomplete data");
            if (uring_unplaced_ > 0) {
                // SQEs that were never handed to the kernel cannot race with us: a safe sync fallback.
                for (std::size_t i = inflight_reqs_.size() - uring_unplaced_; i < inflight_reqs_.size(); ++i) {
                    record_read_result(read_fallback(inflight_reqs_[i]));
                }
                uring_unplaced_ = 0;
            }
        } else {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this]() { return active_workers_ == 0; });
        }
        return !batch_failed_.exchange(false, std::memory_order_relaxed);
    }

    void wait_batch_checked() {
        if (!wait_batch()) throw std::runtime_error("NVMe read batch failed; refusing to use incomplete data");
    }

private:
    // ---------------------------------------------------------------------
    // io_uring bookkeeping
    //   user_data layout: [ generation : 32 ][ request index : 32 ]
    //   A CQE whose generation does not match the current batch is stale and
    //   is dropped instead of being used to index the wrong request slot.
    //   uring_pending_ counts SQEs that were actually handed to the kernel;
    //   uring_unplaced_ counts requests whose SQE was never filled, which are
    //   the only ones a synchronous fallback may touch (no write race).
    // ---------------------------------------------------------------------
    static uint64_t make_user_data(unsigned gen, std::size_t idx) noexcept {
        return (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(idx & 0xFFFFFFFFULL);
    }

    long enter_ring(unsigned to_submit, unsigned min_complete) noexcept {
        return syscall(__NR_io_uring_enter, ring_fd_, to_submit, min_complete,
                       min_complete ? static_cast<unsigned>(IORING_ENTER_GETEVENTS) : 0U, nullptr, 0);
    }

    void submit_inline(const std::vector<IoReadReq> &reqs) {
        inflight_reqs_ = reqs;
        uring_gen_ = (uring_gen_ + 1U) & 0xFFFFFFFFU;
        uring_pending_ = 0;
        uring_unplaced_ = 0;
        const std::size_t n = reqs.size();
        const unsigned smask = *sq_mask_;
        std::size_t placed = 0;
        int full_spins = 0;
        while (placed < n) {
            const unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            const unsigned room = sq_entries_ - (tail - head);
            if (room == 0) { // ring full: let the kernel drain a slot, do not overwrite live SQEs
                const long rc = enter_ring(0, 1);
                if (rc < 0 && errno != EINTR) { uring_broken_ = true; break; }
                if (++full_spins < 4096) continue;
                uring_broken_ = true; // no forward progress: never spin forever
                break;
            }
            const unsigned to_fill = static_cast<unsigned>(std::min<std::size_t>(n - placed, room));
            for (unsigned i = 0; i < to_fill; ++i) {
                const std::size_t ri = placed + i;
                const unsigned idx = tail++ & smask;
                struct io_uring_sqe *sqe = &sqes_[idx];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = IORING_OP_READ;
                sqe->fd = fd_;
                sqe->off = reqs[ri].file_offset;
                sqe->addr = reinterpret_cast<uint64_t>(reqs[ri].dst_aligned);
                sqe->len = static_cast<uint32_t>(reqs[ri].bytes);
                sqe->user_data = make_user_data(uring_gen_, ri);
                sq_array_[idx] = idx;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            placed += to_fill;
            uring_pending_ += to_fill; // the kernel owns these SQEs from now on
            unsigned consumed = 0;
            int spins = 0;
            while (consumed < to_fill) {
                const long rc = enter_ring(to_fill - consumed, 0);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    if ((errno == EAGAIN || errno == EBUSY) && ++spins < 64) continue;
                    uring_broken_ = true;
                    break;
                }
                if (rc == 0) { if (++spins < 64) continue; uring_broken_ = true; break; }
                consumed += static_cast<unsigned>(rc);
            }
            if (uring_broken_) break;
        }
        uring_unplaced_ = n - placed;
    }

    // Blocks until every SQE handed to the kernel has produced a CQE. There is deliberately
    // no timeout: waiting forever on a desynchronised ring is preferred over consuming a
    // half-filled buffer. A permanent stall therefore surfaces as a hang, not as bad logits.
    void drain_cq() {
        int spins = 0;
        while (uring_pending_ > 0) {
            unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
            const unsigned ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (head != ctail && uring_pending_ > 0) {
                const struct io_uring_cqe &cqe = cqes_[head & *cq_mask_];
                const unsigned gen = static_cast<unsigned>(cqe.user_data >> 32);
                const std::size_t idx = static_cast<std::size_t>(cqe.user_data & 0xFFFFFFFFULL);
                if (gen == uring_gen_ && idx < inflight_reqs_.size()) {
                    check_cqe(inflight_reqs_[idx], cqe.res);
                    uring_pending_--;
                } else {
                    // Stale/garbage completion: never let it index another batch's request.
                    std::fprintf(stderr, "[IO] WARNING: dropping stale CQE (gen %u != %u, idx %zu)\n",
                                 gen, uring_gen_, idx);
                }
                head++;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
            if (uring_pending_ > 0) {
                const long rc = enter_ring(0, static_cast<unsigned>(uring_pending_));
                if (rc < 0 && errno != EINTR) {
                    if (++spins < 64) continue;
                    uring_broken_ = true;
                    break;
                }
            }
        }
    }

    // A CQE with res != requested bytes means the kernel did not fill dst (e.g. -EINVAL when
    // dst is not aligned to the device's dma_alignment, typically 512 B on SATA/AHCI).
    // Without this check the caller silently consumes stale buffer contents.
    void check_cqe(const IoReadReq &r, int res) {
        if (res < 0 || static_cast<std::size_t>(res) != r.bytes) record_read_result(read_fallback(r, res));
    }

    // Re-reads one request through a page-aligned bounce buffer, which satisfies O_DIRECT
    // alignment rules on any block device, then copies into the caller's buffer.
    bool read_fallback(const IoReadReq &r, int first_res = 0) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                         "[IO] WARNING: O_DIRECT read failed or was short (res=%d%s%s, dst=%p, off=%llu, len=%zu); "
                         "falling back to bounce-buffer reads. Check /sys/block/<dev>/queue/dma_alignment.\n",
                         first_res, first_res < 0 ? ", " : "", first_res < 0 ? std::strerror(-first_res) : "",
                         r.dst_aligned, static_cast<unsigned long long>(r.file_offset), r.bytes);
        }
        constexpr uint64_t kPage = 4096;
        const uint64_t start = r.file_offset & ~(kPage - 1);
        const uint64_t head_skip = r.file_offset - start;
        const std::size_t span = static_cast<std::size_t>(((head_skip + r.bytes + kPage - 1) / kPage) * kPage);
        void *bounce = nullptr;
        if (posix_memalign(&bounce, kPage, span) != 0 || bounce == nullptr) {
            std::fprintf(stderr, "[IO] ERROR: bounce buffer allocation failed (%zu B)\n", span);
            return false;
        }
        std::size_t done = 0;
        while (done < span) {
            const ssize_t got = pread(fd_, static_cast<char *>(bounce) + done, span - done,
                                      static_cast<off_t>(start + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) break; // error or EOF
            done += static_cast<std::size_t>(got);
        }
        const std::size_t avail = done > head_skip ? done - static_cast<std::size_t>(head_skip) : 0;
        const std::size_t ncopy = avail < r.bytes ? avail : r.bytes;
        if (ncopy == r.bytes) std::memcpy(r.dst_aligned, static_cast<char *>(bounce) + head_skip, ncopy);
        if (ncopy < r.bytes) {
            std::fprintf(stderr, "[IO] ERROR: short read at off=%llu (%zu/%zu B); batch failed\n",
                         static_cast<unsigned long long>(r.file_offset), ncopy, r.bytes);
        }
        std::free(bounce);
        return ncopy == r.bytes;
    }

    void record_read_result(bool ok) noexcept {
        if (!ok) batch_failed_.store(true, std::memory_order_relaxed);
    }

    bool init_io_uring(unsigned entries) {
        if (entries < 8) entries = 8;
        struct io_uring_params p{};
        int rfd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
        if (rfd < 0) return false;
        ring_fd_ = rfd;
        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }
        sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) { close(rfd); ring_fd_ = -1; return false; }
        cq_ptr_ = (p.features & IORING_FEAT_SINGLE_MMAP)
            ? sq_ptr_
            : mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        if (cq_ptr_ == MAP_FAILED) { munmap(sq_ptr_, sq_sz_); close(rfd); ring_fd_ = -1; return false; }
        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe *>(
            mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { destroy_io_uring(); return false; }

        sq_head_  = reinterpret_cast<unsigned *>(static_cast<char *>(sq_ptr_) + p.sq_off.head);
        sq_tail_  = reinterpret_cast<unsigned *>(static_cast<char *>(sq_ptr_) + p.sq_off.tail);
        sq_mask_  = reinterpret_cast<unsigned *>(static_cast<char *>(sq_ptr_) + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned *>(static_cast<char *>(sq_ptr_) + p.sq_off.array);
        cq_head_  = reinterpret_cast<unsigned *>(static_cast<char *>(cq_ptr_) + p.cq_off.head);
        cq_tail_  = reinterpret_cast<unsigned *>(static_cast<char *>(cq_ptr_) + p.cq_off.tail);
        cq_mask_  = reinterpret_cast<unsigned *>(static_cast<char *>(cq_ptr_) + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe *>(static_cast<char *>(cq_ptr_) + p.cq_off.cqes);
        sq_entries_ = p.sq_entries;
        return true;
    }

    void destroy_io_uring() {
        if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sqes_sz_);
        if (cq_ptr_ && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
        if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_sz_);
        if (ring_fd_ >= 0) close(ring_fd_);
        ring_fd_ = -1;
    }

    void run_uring_batch(const std::vector<IoReadReq> &reqs) {
        uring_gen_ = (uring_gen_ + 1U) & 0xFFFFFFFFU;
        uring_pending_ = 0;
        const std::size_t n = reqs.size();
        const unsigned smask = *sq_mask_;
        std::size_t submitted = 0;
        std::size_t completed = 0;
        while (completed < n) {
            unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            const unsigned sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            unsigned room = sq_entries_ - (tail - sq_head);
            unsigned to_sub = 0;
            while (room > 0 && submitted < n) {
                const unsigned idx = tail & smask;
                struct io_uring_sqe *sqe = &sqes_[idx];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = IORING_OP_READ;
                sqe->fd = fd_;
                sqe->off = reqs[submitted].file_offset;
                sqe->addr = reinterpret_cast<uint64_t>(reqs[submitted].dst_aligned);
                sqe->len = static_cast<uint32_t>(reqs[submitted].bytes);
                sqe->user_data = make_user_data(uring_gen_, submitted);
                sq_array_[idx] = idx;
                tail++; room--; to_sub++; submitted++; uring_pending_++;
            }
            if (to_sub > 0) __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            const unsigned min_w = (submitted == n) ? static_cast<unsigned>(uring_pending_)
                                                    : static_cast<unsigned>(std::min<int>(qd_, static_cast<int>(uring_pending_)));
            if (to_sub > 0 || min_w > 0) {
                const long rc = enter_ring(to_sub, min_w > 0 ? min_w : 0U);
                if (rc < 0 && errno != EINTR) {
                    std::fprintf(stderr, "[IO] ERROR: io_uring_enter failed (%s) in worker thread\n", std::strerror(errno));
                    uring_broken_ = true;
                    return; // never spin forever on a dead ring
                }
            }
            unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
            const unsigned ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (head != ctail) {
                const struct io_uring_cqe &cqe = cqes_[head & *cq_mask_];
                const unsigned gen = static_cast<unsigned>(cqe.user_data >> 32);
                const std::size_t idx = static_cast<std::size_t>(cqe.user_data & 0xFFFFFFFFULL);
                if (gen == uring_gen_ && idx < n) check_cqe(reqs[idx], cqe.res);
                completed++;
                if (uring_pending_ > 0) uring_pending_--;
                head++;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen_gen]() { return stop_ || batch_gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = batch_gen_;
            }
            const std::size_t n = owned_reqs_.size();
            while (true) {
                const std::size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                const auto &r = owned_reqs_[idx];
                const ssize_t got = pread(fd_, r.dst_aligned, r.bytes, static_cast<off_t>(r.file_offset));
                if (got < 0 || static_cast<std::size_t>(got) != r.bytes) record_read_result(read_fallback(r));
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_workers_--;
                if (active_workers_ == 0) done_cv_.notify_all();
            }
        }
    }

    std::atomic<bool> batch_failed_{false};
    int fd_ = -1;
    int qd_ = 6;
    // io_uring state
    int ring_fd_ = -1;
    void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
    struct io_uring_sqe *sqes_ = nullptr;
    std::size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
    unsigned *sq_tail_ = nullptr, *sq_head_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
    unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
    struct io_uring_cqe *cqes_ = nullptr;
    std::thread uring_thread_;
    bool uring_active_ = false;
    unsigned sq_entries_ = 0;
    std::size_t uring_pending_ = 0;
    std::size_t uring_unplaced_ = 0;
    unsigned uring_gen_ = 0;
    bool uring_broken_ = false;
    std::vector<IoReadReq> inflight_reqs_; // copy of the in-flight batch, indexed by CQE user_data
    // multi-QD pread pool state
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<IoReadReq> owned_reqs_;
    std::atomic<std::size_t> next_idx_{0};
    int active_workers_ = 0;
    uint64_t batch_gen_ = 0;
    bool stop_ = false;
};

// ============================================================================
// Storage-Aligned Expert Shard Store on NVMe (O_DIRECT, 4096-byte page aligned)
// Each shard = M_SHARD x K_SHARD = 512 x 2048 = 1,048,576 weights (1.0M params).
//   - Format A2 (2.00 bpw): exact 256 KiB/shard on SSD (optimal TWSC NVMe block!)
//   - Format D2 (tANS+GFNI 70% zeros, 1.183 bpw): ~160 KiB/shard (37.5% smaller!)
//   - Format D2 (tANS+GFNI 80% zeros, 0.925 bpw): ~128 KiB/shard (50.0% smaller!)
// ============================================================================
struct ExpertShardHeader {
    uint32_t magic;         // 0x4E313030 ("N100")
    uint32_t format;        // 0 = A2 2.0bpw, 1 = D2 tANS+GFNI
    uint32_t M;
    uint32_t K;
    uint32_t payload_bytes; // total bytes inside shard record
    uint32_t mask_bytes;    // for D2
    uint32_t sign_bytes;    // for D2
    uint32_t _reserved;
};

inline std::size_t align_up_4k(std::size_t n) noexcept {
    return ((n + 4095ULL) / 4096ULL) * 4096ULL;
}

// Serializes one D2 TansGfniWeights shard into a self-contained 4K-aligned flat buffer
// so a single O_DIRECT NVMe read fetches the complete executable shard!
inline std::vector<uint8_t> serialize_d2_shard(const TansGfniWeights &w) {
    // Layout: [Header(32)] [DecTable(1024)] [init_states(M)] [row_sum_128(M*4)]
    //         [mask_off((M+1)*8)] [sign_off((M+1)*8)] [tans_masks] [signs]
    const std::size_t M = static_cast<std::size_t>(w.M);
    const std::size_t sz_hdr = sizeof(ExpertShardHeader);
    const std::size_t sz_dec = sizeof(w.codec.dec_table);
    const std::size_t sz_ist = M;
    const std::size_t sz_sum = M * sizeof(int32_t);
    const std::size_t sz_moff = (M + 1) * sizeof(uint64_t);
    const std::size_t sz_soff = (M + 1) * sizeof(uint64_t);
    const std::size_t sz_msk = w.tans_masks.byte_size();
    const std::size_t sz_sgn = w.signs.byte_size();
    const std::size_t total = sz_hdr + sz_dec + sz_ist + sz_sum + sz_moff + sz_soff + sz_msk + sz_sgn;
    const std::size_t aligned = align_up_4k(total);

    std::vector<uint8_t> buf(aligned, 0);
    ExpertShardHeader hdr{0x4E313030U, 1U, static_cast<uint32_t>(w.M), static_cast<uint32_t>(w.K),
                          static_cast<uint32_t>(total), static_cast<uint32_t>(sz_msk), static_cast<uint32_t>(sz_sgn), 0};
    std::size_t off = 0;
    auto push = [&](const void *src, std::size_t n) { std::memcpy(buf.data() + off, src, n); off += n; };
    push(&hdr, sz_hdr);
    push(w.codec.dec_table.data(), sz_dec);
    push(w.init_states.data(), sz_ist);
    push(w.row_sum_128.data(), sz_sum);
    push(w.mask_row_byte_off.data(), sz_moff);
    push(w.sign_row_byte_off.data(), sz_soff);
    push(w.tans_masks.data(), sz_msk);
    push(w.signs.data(), sz_sgn);
    return buf;
}

// Executes a flat serialized D2 tANS+GFNI shard straight from the O_DIRECT receive buffer (ZERO copy!)
inline void execute_d2_shard_inplace(
    const uint8_t *flat_buf, const uint8_t *x_u8, int32_t *y, int num_threads) {
    ExpertShardHeader hdr{};
    std::memcpy(&hdr, flat_buf, sizeof(hdr));
    const int M = static_cast<int>(hdr.M);
    const int K = static_cast<int>(hdr.K);
    const int chunks = K / 32;

    std::size_t off = sizeof(hdr);
    const auto *dec = reinterpret_cast<const TansDecEntry *>(flat_buf + off); off += 256 * sizeof(TansDecEntry);
    const uint8_t *init_st = flat_buf + off; off += static_cast<std::size_t>(M);
    const auto *bias = reinterpret_cast<const int32_t *>(flat_buf + off); off += static_cast<std::size_t>(M) * sizeof(int32_t);
    const auto *m_off = reinterpret_cast<const uint64_t *>(flat_buf + off); off += (static_cast<std::size_t>(M) + 1) * sizeof(uint64_t);
    const auto *s_off = reinterpret_cast<const uint64_t *>(flat_buf + off); off += (static_cast<std::size_t>(M) + 1) * sizeof(uint64_t);
    const uint8_t *m_base = flat_buf + off; off += hdr.mask_bytes;
    const uint8_t *s_base = flat_buf + off;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const uint8_t *mr0 = m_base + m_off[m + 0], *mr1 = m_base + m_off[m + 1];
        const uint8_t *mr2 = m_base + m_off[m + 2], *mr3 = m_base + m_off[m + 3];
        uint32_t st0 = init_st[m + 0], st1 = init_st[m + 1], st2 = init_st[m + 2], st3 = init_st[m + 3];
        uint64_t mbp0 = 0, mbp1 = 0, mbp2 = 0, mbp3 = 0;

        const uint8_t *sr0 = s_base + s_off[m + 0], *sr1 = s_base + s_off[m + 1];
        const uint8_t *sr2 = s_base + s_off[m + 2], *sr3 = s_base + s_off[m + 3];
        uint64_t sbp0 = 0, sbp1 = 0, sbp2 = 0, sbp3 = 0;

        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A = gfni_shuf_A_const();
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        auto tans_step = [&](uint32_t &st, const uint8_t *mr, uint64_t &mbp) -> uint32_t {
            const TansDecEntry e = dec[st];
            const uint64_t raw = load_u64_unaligned(mr + (mbp >> 3)) >> (mbp & 7U);
            const uint32_t bits = static_cast<uint32_t>(_bzhi_u64(raw, e.nb_bits));
            mbp += e.nb_bits;
            st = static_cast<uint32_t>(e.base_state) + bits;
            return static_cast<uint32_t>(e.sym);
        };
        auto finish_row = [&](uint32_t mask32, const uint8_t *sr, uint64_t &sbp) -> __m256i {
            const uint32_t pop = static_cast<uint32_t>(__builtin_popcount(mask32));
            const uint64_t raw = load_u64_unaligned(sr + (sbp >> 3)) >> (sbp & 7U);
            sbp += pop;
            const uint32_t minus32 = _pdep_u32(static_cast<uint32_t>(raw), mask32);
            return gfni_decode_ternary32(mask32, minus32, bit_sel, shuf_A);
        };

        for (int c = 0; c < chunks; ++c) {
            uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            for (int n = 0; n < 8; ++n) {
                const int sh = n * 4;
                m0 |= tans_step(st0, mr0, mbp0) << sh;
                m1 |= tans_step(st1, mr1, mbp1) << sh;
                m2 |= tans_step(st2, mr2, mbp2) << sh;
                m3 |= tans_step(st3, mr3, mbp3) << sh;
            }
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + c * 32));
            a0 = _mm256_dpbusd_epi32(a0, xv, finish_row(m0, sr0, sbp0));
            a1 = _mm256_dpbusd_epi32(a1, xv, finish_row(m1, sr1, sbp1));
            a2 = _mm256_dpbusd_epi32(a2, xv, finish_row(m2, sr2, sbp2));
            a3 = _mm256_dpbusd_epi32(a3, xv, finish_row(m3, sr3, sbp3));
        }
        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// RAII NVMe O_DIRECT Expert Store file (always cleans up /tmp file on exit!)
class NvmeExpertStore {
public:
    std::string path;
    std::size_t record_bytes = 0;
    int num_records = 0;
    int fd = -1;

    NvmeExpertStore(const std::string &p, const uint8_t *template_record, std::size_t rec_bytes, int count)
        : path(p), record_bytes(align_up_4k(rec_bytes)), num_records(count) {
        int wfd = open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (wfd < 0) throw std::runtime_error("Failed to create NVMe store file");
        std::vector<uint8_t> page_rec(record_bytes, 0);
        std::memcpy(page_rec.data(), template_record, rec_bytes);
        for (int i = 0; i < count; ++i) {
            if (write(wfd, page_rec.data(), record_bytes) != static_cast<ssize_t>(record_bytes)) {
                close(wfd);
                unlink(path.c_str());
                throw std::runtime_error("Write failed on NVMe store file");
            }
        }
        fsync(wfd);
        posix_fadvise(wfd, 0, static_cast<off_t>(record_bytes * static_cast<std::size_t>(count)), POSIX_FADV_DONTNEED);
        close(wfd);

        fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) {
            unlink(path.c_str());
            throw std::runtime_error("open O_DIRECT failed on NVMe store file");
        }
    }

    ~NvmeExpertStore() {
        if (fd >= 0) close(fd);
        if (!path.empty()) unlink(path.c_str());
    }

    NvmeExpertStore(const NvmeExpertStore &) = delete;
    NvmeExpertStore &operator=(const NvmeExpertStore &) = delete;
};

} // namespace n100
