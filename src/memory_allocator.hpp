#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <sys/mman.h>

namespace n100 {

// Aligned buffer using 2 MiB alignment + MADV_HUGEPAGE (critical when Linux THP=[madvise]).
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t count, bool use_hugepage = true) : count_(count) {
        static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer requires trivially copyable T");
        if (count == 0) return;
        const std::size_t max_align = use_hugepage ? (2ULL * 1024ULL * 1024ULL) : 64ULL;
        if (count > (SIZE_MAX - max_align) / sizeof(T)) {
            throw std::bad_alloc();
        }
        const std::size_t bytes = count * sizeof(T);
        // Buffers >= 4 KiB may be O_DIRECT targets: SATA/AHCI disks require 512 B DMA alignment
        // (dma_alignment=511), so use page alignment instead of 64 B.
        const std::size_t align = (use_hugepage && bytes >= 65536) ? (2ULL * 1024ULL * 1024ULL)
                                : (bytes >= 4096 ? 4096ULL : 64ULL);
        const std::size_t alloc_bytes = ((bytes + align - 1) / align) * align;
        void *ptr = nullptr;
        if (posix_memalign(&ptr, align, alloc_bytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        if (use_hugepage && bytes >= 65536) {
            madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
        }
        std::memset(ptr, 0, alloc_bytes);
        data_ = static_cast<T *>(ptr);
        bytes_ = alloc_bytes;
    }

    ~AlignedBuffer() {
        std::free(data_);
    }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;

    AlignedBuffer(AlignedBuffer &&other) noexcept
        : data_(other.data_), count_(other.count_), bytes_(other.bytes_) {
        other.data_ = nullptr;
        other.count_ = 0;
        other.bytes_ = 0;
    }

    AlignedBuffer &operator=(AlignedBuffer &&other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_ = other.data_;
            count_ = other.count_;
            bytes_ = other.bytes_;
            other.data_ = nullptr;
            other.count_ = 0;
            other.bytes_ = 0;
        }
        return *this;
    }

    T *data() noexcept { return data_; }
    const T *data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t byte_size() const noexcept { return count_ * sizeof(T); }

    T &operator[](std::size_t i) noexcept { return data_[i]; }
    const T &operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    T *data_ = nullptr;
    std::size_t count_ = 0;
    std::size_t bytes_ = 0;
};

} // namespace n100
