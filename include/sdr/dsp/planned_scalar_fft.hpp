#pragma once

#include "sdr/dsp/aligned_buffer.hpp"
#include "sdr/dsp/fft_engine.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sdr::dsp {

/// Planned scalar radix-2 DIT FFT using precomputed twiddle tables,
/// bit-reversal indices, and 32-byte aligned SoA real/imaginary buffers.
class PlannedScalarFft final : public IFftEngine {
public:
    static constexpr size_t kMaxFftSize = 65536;
    static constexpr size_t kSimdAlignment = AlignedFloatBuffer::kAlignment;

    explicit PlannedScalarFft(size_t initial_fft_size = 0);
    ~PlannedScalarFft() override = default;

    PlannedScalarFft(const PlannedScalarFft&) = delete;
    PlannedScalarFft& operator=(const PlannedScalarFft&) = delete;
    PlannedScalarFft(PlannedScalarFft&&) = delete;
    PlannedScalarFft& operator=(PlannedScalarFft&&) = delete;

    void init(size_t fft_size) override;
    void execute(const std::complex<float>* in, std::complex<float>* out) override;

    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] size_t auxiliary_memory_bytes() const noexcept override;

private:
    size_t fft_size_{0};
    std::vector<uint32_t> bit_rev_;
    AlignedFloatBuffer twiddles_re_;
    AlignedFloatBuffer twiddles_im_;
    AlignedFloatBuffer work_re_;
    AlignedFloatBuffer work_im_;
};

} // namespace sdr::dsp
