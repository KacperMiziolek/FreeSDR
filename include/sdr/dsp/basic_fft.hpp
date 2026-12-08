#pragma once

#include "sdr/dsp/fft_engine.hpp"
#include <complex>
#include <cstddef>
#include <string>

namespace sdr::dsp {

/// Iterative radix-2 decimation-in-time (DIT) Cooley-Tukey FFT in scalar C++20.
/// Supports power-of-two sizes 1 <= N <= 65536 using on-the-fly cos/sin twiddles
/// with zero persistent tables and zero steady-state allocations.
class BasicFft final : public IFftEngine {
public:
    static constexpr size_t kMaxFftSize = 65536;

    explicit BasicFft(size_t initial_fft_size = 0);
    ~BasicFft() override = default;

    BasicFft(const BasicFft&) = default;
    BasicFft& operator=(const BasicFft&) = default;
    BasicFft(BasicFft&&) noexcept = default;
    BasicFft& operator=(BasicFft&&) noexcept = default;

    void init(size_t fft_size) override;
    void execute(const std::complex<float>* in, std::complex<float>* out) override;

    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] size_t auxiliary_memory_bytes() const noexcept override;

private:
    size_t fft_size_{0};
};

} // namespace sdr::dsp
