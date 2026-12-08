#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <new>
#include <utility>

namespace sdr::dsp {

/// Explicit >= 32-byte aligned RAII buffer for contiguous float arrays.
///
/// Uses C++17 over-aligned ::operator new / ::operator delete with std::align_val_t{32}
/// so every non-empty allocation is guaranteed 32-byte aligned regardless of element count.
class AlignedFloatBuffer {
public:
    static constexpr size_t kAlignment = 32;
    static_assert(std::has_single_bit(kAlignment));

    AlignedFloatBuffer() noexcept = default;
    ~AlignedFloatBuffer() noexcept {
        reset();
    }

    AlignedFloatBuffer(const AlignedFloatBuffer&) = delete;
    AlignedFloatBuffer& operator=(const AlignedFloatBuffer&) = delete;

    AlignedFloatBuffer(AlignedFloatBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    AlignedFloatBuffer& operator=(AlignedFloatBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void allocate(size_t count) {
        if (count == 0) {
            reset();
            return;
        }
        if (count == size_ && data_ != nullptr) {
            return;
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw std::bad_alloc();
        }
        void* raw = ::operator new(count * sizeof(float), std::align_val_t{kAlignment});
        auto* new_ptr = static_cast<float*>(raw);
        std::fill_n(new_ptr, count, 0.0f);
        reset();
        data_ = new_ptr;
        size_ = count;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kAlignment});
            data_ = nullptr;
            size_ = 0;
        }
    }

    [[nodiscard]] float* data() noexcept { return data_; }
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t bytes() const noexcept { return size_ * sizeof(float); }

private:
    float* data_{nullptr};
    size_t size_{0};
};

} // namespace sdr::dsp
