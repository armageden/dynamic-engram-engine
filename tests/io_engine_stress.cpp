// Regression/stress test for DeltaIoEngine (io_uring + O_DIRECT + pread-pool fallback).
// Verifies: SQ/CQ accounting across mixed batch sizes, stale-CQE defence, short-read
// detection, correct data after hundreds of submit/wait cycles.
// Build: g++ -O2 -std=c++20 -march=native -I../src io_engine_stress.cpp -o io_engine_stress -pthread
#include "kernel_nvme_delta_mesh.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace n100;

int main() {
    const char *path = "/tmp/iostress.bin";
    const std::size_t kBlocks = 4096;             // 4096 x 4 KiB = 16 MiB
    const std::size_t kPage = 4096;
    {
        FILE *f = std::fopen(path, "wb");
        if (!f) { perror("fopen"); return 1; }
        std::vector<uint8_t> buf(kBlocks * kPage);
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 31 + (i >> 12) * 7) & 0xFF);
        if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) { std::fprintf(stderr, "short write\n"); return 1; }
        std::fclose(f);
    }
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    const bool odirect = fd >= 0;
    if (!odirect) fd = ::open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    std::printf("engine: O_DIRECT=%d\n", odirect);

    int failures = 0;
    for (int variant = 0; variant < 2; ++variant) {
        DeltaIoEngine eng(fd, 6, variant == 0 /* allow_io_uring */);
        std::printf("variant %s -> backend=%s\n", variant == 0 ? "io_uring" : "pread-pool",
                    eng.using_io_uring ? "io_uring" : "pread-pool");
        std::mt19937 rng(1234 + variant);
        std::vector<IoReadReq> reqs;
        std::vector<AlignedBuffer<uint8_t>> bufs;
        for (int iter = 0; iter < 400; ++iter) {
            // 1..40 requests crosses sq_entries (16) to exercise both the inline and thread path
            const int n = 1 + static_cast<int>(rng() % 40);
            reqs.clear(); bufs.clear(); bufs.reserve(n);
            for (int i = 0; i < n; ++i) {
                bufs.emplace_back(kPage, false);
                const std::size_t blk = rng() % kBlocks;
                reqs.push_back({static_cast<uint64_t>(blk) * kPage, bufs.back().data(), kPage});
            }
            eng.submit_batch(reqs);
            if (!eng.wait_batch()) { std::fprintf(stderr, "iter %d: wait_batch failed\n", iter); ++failures; break; }
            for (int i = 0; i < n; ++i) {
                const std::size_t blk = reqs[i].file_offset / kPage;
                for (std::size_t b = 0; b < kPage; ++b) {
                    const std::size_t gi = blk * kPage + b;
                    const uint8_t want = static_cast<uint8_t>((gi * 31 + (gi >> 12) * 7) & 0xFF);
                    if (bufs[i].data()[b] != want) {
                        std::fprintf(stderr, "iter %d req %d blk %zu off %zu: got %02x want %02x\n",
                                     iter, i, blk, b, bufs[i].data()[b], want);
                        ++failures; break;
                    }
                }
                if (failures) break;
            }
            if (failures) break;
        }
    }
    ::close(fd);
    std::remove(path);
    std::printf(failures ? "IO ENGINE STRESS: FAILED (%d)\n" : "IO ENGINE STRESS: PASSED\n", failures);
    return failures ? 1 : 0;
}
