#pragma once

#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stop_token>
#include <type_traits>
#include <vector>

namespace sdr::core {

/// Thread-safe bounded ring-buffer queue with cooperative stop_token cancellation.
/// Pre-allocates all capacity slots during construction to avoid steady-state allocations.
template <typename T>
class BoundedQueue {
    static_assert(std::is_nothrow_destructible_v<T>, "T must be nothrow destructible");

public:
    explicit BoundedQueue(size_t capacity)
        : capacity_(capacity), buffer_(capacity) {
        assert(capacity > 0 && "BoundedQueue capacity must be strictly positive");
    }

    ~BoundedQueue() = default;

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;
    BoundedQueue(BoundedQueue&&) = delete;
    BoundedQueue& operator=(BoundedQueue&&) = delete;

    /// Non-blocking push for real-time producer callbacks; returns false when the queue is full.
    bool try_push(T item) noexcept {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (count_ >= capacity_) {
                return false;
            }
            buffer_[tail_] = std::move(item);
            tail_ = (tail_ + 1) % capacity_;
            ++count_;
        }
        cv_not_empty_.notify_one();
        return true;
    }

    /// Blocking pop; drains queued items before returning false when st is stopped and the queue is empty.
    bool pop_wait(T& out_item, std::stop_token st) {
        std::unique_lock<std::mutex> lock(mutex_);
        const bool success = cv_not_empty_.wait(lock, st, [this] { return count_ > 0; });
        if (!success) {
            return false;
        }
        out_item = std::move(*buffer_[head_]);
        buffer_[head_].reset(); // Release stored handle immediately so pooled buffers recycle promptly.
        head_ = (head_ + 1) % capacity_;
        --count_;
        lock.unlock();
        cv_not_full_.notify_one();
        return true;
    }

    [[nodiscard]] size_t size() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return count_;
    }

    /// Removes all queued elements and wakes waiting consumers.
    void clear() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < capacity_; ++i) {
            buffer_[i].reset();
        }
        head_ = 0;
        tail_ = 0;
        count_ = 0;
        cv_not_full_.notify_all();
        cv_not_empty_.notify_all();
    }

private:
    const size_t capacity_;
    std::vector<std::optional<T>> buffer_;
    size_t head_{0};
    size_t tail_{0};
    size_t count_{0};

    mutable std::mutex mutex_;
    std::condition_variable_any cv_not_empty_;
    std::condition_variable_any cv_not_full_;
};

} // namespace sdr::core
