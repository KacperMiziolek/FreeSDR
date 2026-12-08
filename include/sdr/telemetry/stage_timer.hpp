#pragma once

#include <chrono>
#include <cstdint>

namespace sdr::telemetry {

/// High-precision monotonic timer built on std::chrono::steady_clock.
class StageTimer {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    StageTimer() noexcept : start_(Clock::now()) {}

    void restart() noexcept {
        start_ = Clock::now();
    }

    [[nodiscard]] uint64_t elapsed_ns() const noexcept {
        const auto now = Clock::now();
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - start_).count());
    }

    [[nodiscard]] uint32_t elapsed_us() const noexcept {
        const auto now = Clock::now();
        return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - start_).count());
    }

    [[nodiscard]] double elapsed_ms() const noexcept {
        const auto now = Clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    TimePoint start_;
};

} // namespace sdr::telemetry
