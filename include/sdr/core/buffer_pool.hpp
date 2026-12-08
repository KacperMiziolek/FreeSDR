#pragma once

#include "sdr/core/types.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace sdr::core {

/// Thread-safe intrusive pool of pre-allocated SampleBlock buffers.
///
/// SampleBlock payloads and ControlBlockSlot storage are allocated upfront at
/// construction. Calling acquire() passes ControlBlockAllocator and BlockDeleter
/// to std::shared_ptr so checked-out handles incur zero heap allocations during
/// steady-state streaming and automatically return to the free list when all
/// shared references drop to zero.
class BufferPool {
public:
    explicit BufferPool(size_t initial_blocks = 32, size_t block_capacity = SampleBlock::CAPACITY);
    ~BufferPool() = default;

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;
    BufferPool(BufferPool&&) = delete;
    BufferPool& operator=(BufferPool&&) = delete;

    /// Returns a pooled SampleBlockPtr or nullptr if the pool is exhausted (non-blocking I/O).
    [[nodiscard]] SampleBlockPtr acquire();

private:
    struct PoolCore;

    union ControlBlockSlot {
        ControlBlockSlot* next;
        alignas(std::max_align_t) std::array<uint8_t, 128> storage;
    };

    template <typename T>
    struct ControlBlockAllocator {
        using value_type = T;

        std::shared_ptr<PoolCore> core;

        ControlBlockAllocator() noexcept = default;
        explicit ControlBlockAllocator(std::shared_ptr<PoolCore> c) noexcept : core(std::move(c)) {}

        template <typename U>
        ControlBlockAllocator(const ControlBlockAllocator<U>& other) noexcept : core(other.core) {}

        T* allocate(size_t n);
        void deallocate(T* p, size_t n) noexcept;

        template <typename U>
        bool operator==(const ControlBlockAllocator<U>& other) const noexcept {
            return core == other.core;
        }
    };

    struct PoolCore {
        std::mutex mutex;
        SampleBlock* free_head{nullptr};
        ControlBlockSlot* free_cb_head{nullptr};
        std::vector<std::unique_ptr<SampleBlock>> storage;
        std::vector<ControlBlockSlot> cb_storage;

        void recycle(SampleBlock* block) noexcept;
        void* allocate_control_block(size_t bytes);
        void deallocate_control_block(void* ptr, size_t bytes) noexcept;
    };

    struct BlockDeleter {
        std::shared_ptr<PoolCore> core;
        void operator()(SampleBlock* block) const noexcept;
    };

    std::shared_ptr<PoolCore> core_;
};

} // namespace sdr::core
