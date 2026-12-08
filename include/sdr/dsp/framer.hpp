#pragma once

#include <vector>
#include <complex>
#include <cstddef>
#include <algorithm>

namespace sdr::dsp {

/// Non-overlapping framer assembling fixed-size FFT frames from arbitrary input blocks.
/// Incomplete trailing samples stay in pre-allocated residual storage; whole frames
/// inside the input span are dispatched in place without copying.
class Framer {
public:
    explicit Framer(size_t frame_size = 4096) : frame_size_(frame_size) {
        residual_.resize(frame_size_);
    }

    void set_frame_size(size_t frame_size) {
        frame_size_ = frame_size;
        residual_.resize(frame_size_);
        reset();
    }

    void reset() noexcept {
        residual_count_ = 0;
    }

    [[nodiscard]] size_t frame_size() const noexcept {
        return frame_size_;
    }

    /// Invokes handler(const std::complex<float>* frame_ptr) for each completed frame of frame_size() samples.
    template <typename FrameHandler>
    void process_frames(const std::complex<float>* in, size_t count, FrameHandler&& handler) {
        if (!in || count == 0 || frame_size_ == 0) {
            return;
        }

        size_t in_offset = 0;

        if (residual_count_ > 0) {
            const size_t needed = frame_size_ - residual_count_;
            if (count >= needed) {
                std::copy(in, in + needed, residual_.data() + residual_count_);
                handler(residual_.data());
                residual_count_ = 0;
                in_offset = needed;
            } else {
                std::copy(in, in + count, residual_.data() + residual_count_);
                residual_count_ += count;
                return;
            }
        }

        while (in_offset + frame_size_ <= count) {
            handler(in + in_offset);
            in_offset += frame_size_;
        }

        if (in_offset < count) {
            const size_t rem = count - in_offset;
            std::copy(in + in_offset, in + count, residual_.data());
            residual_count_ = rem;
        }
    }

private:
    size_t frame_size_{4096};
    size_t residual_count_{0};
    std::vector<std::complex<float>> residual_;
};

} // namespace sdr::dsp
