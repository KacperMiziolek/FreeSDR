#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sdr::gui {

/// Lock-free SPSC triple buffer for frame handoff between the DSP and GUI threads.
///
/// Holds three pre-allocated slots (producer private, consumer private, shared).
/// Producer publishes via shared_state_.exchange(), and consumer acquires fresh frames
/// via compare_exchange_weak() without mutexes or blocking.
template <typename T>
class LockFreeTripleBuffer {
public:
    LockFreeTripleBuffer()
        : write_idx_(0),
          read_idx_(1),
          shared_state_(2) {}

    explicit LockFreeTripleBuffer(const T& initial_val)
        : buffers_{initial_val, initial_val, initial_val},
          write_idx_(0),
          read_idx_(1),
          shared_state_(2) {}

    LockFreeTripleBuffer(const LockFreeTripleBuffer&) = delete;
    LockFreeTripleBuffer& operator=(const LockFreeTripleBuffer&) = delete;
    LockFreeTripleBuffer(LockFreeTripleBuffer&&) = delete;
    LockFreeTripleBuffer& operator=(LockFreeTripleBuffer&&) = delete;

    void publish(const T& item) {
        buffers_[write_idx_] = item;
        commit_write();
    }

    /// Swaps a newly published frame into read_idx_ if available; returns false if none.
    bool update_read() noexcept {
        uint8_t current = shared_state_.load(std::memory_order_acquire);
        uint8_t desired = 0;
        do {
            if ((current & NEW_DATA_FLAG) == 0) {
                return false;
            }
            desired = static_cast<uint8_t>(read_idx_ & INDEX_MASK);
        } while (!shared_state_.compare_exchange_weak(
            current, desired, std::memory_order_acq_rel, std::memory_order_acquire));

        read_idx_ = static_cast<size_t>(current & INDEX_MASK);
        return true;
    }

    [[nodiscard]] const T& read_buffer() const noexcept {
        return buffers_[read_idx_];
    }

private:
    void commit_write() noexcept {
        const uint8_t new_shared = static_cast<uint8_t>((write_idx_ & INDEX_MASK) | NEW_DATA_FLAG);
        const uint8_t prev_shared = shared_state_.exchange(new_shared, std::memory_order_acq_rel);
        write_idx_ = static_cast<size_t>(prev_shared & INDEX_MASK);
    }
    static constexpr uint8_t INDEX_MASK = 0x03;
    static constexpr uint8_t NEW_DATA_FLAG = 0x04;

    std::array<T, 3> buffers_;
    size_t write_idx_{0};
    size_t read_idx_{1};

    // Bits [1:0]: shared buffer index; bit 2: NEW_DATA_FLAG.
    std::atomic<uint8_t> shared_state_{2};
};

} // namespace sdr::gui
