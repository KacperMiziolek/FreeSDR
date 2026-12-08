#pragma once

#include "sdr/dsp/aligned_buffer.hpp"
#include "sdr/dsp/fft_engine.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sdr::dsp {

/// Runtime x86-64 CPU and OS capability flags required to run AVX2 + FMA kernels safely.
struct Avx2SupportInfo {
    bool cpuid_avx{false};
    bool cpuid_avx2{false};
    bool cpuid_fma{false};
    bool cpuid_osxsave{false};
    bool xgetbv_xmm_ymm{false};

    [[nodiscard]] bool is_supported() const noexcept {
        return cpuid_avx && cpuid_avx2 && cpuid_fma && cpuid_osxsave && xgetbv_xmm_ymm;
    }
};

/// Queries CPUID and XGETBV XCR0[2:1] for AVX2 + FMA + OSXSAVE support.
/// Respects any active ScopedAvx2SupportOverride and is safe on any x86-64 CPU.
[[nodiscard]] Avx2SupportInfo query_avx2_support() noexcept;

[[nodiscard]] bool is_avx2_supported() noexcept;

/// RAII scope guard that overrides runtime AVX2 capability probing.
class ScopedAvx2SupportOverride {
public:
    explicit ScopedAvx2SupportOverride(Avx2SupportInfo override_info) noexcept;
    ~ScopedAvx2SupportOverride();

    ScopedAvx2SupportOverride(const ScopedAvx2SupportOverride&) = delete;
    ScopedAvx2SupportOverride& operator=(const ScopedAvx2SupportOverride&) = delete;

private:
    uint32_t prev_state_{0};
};

/// Planned AVX2 + FMA radix-2 DIT FFT using 32-byte aligned SoA buffers.
/// Isolates <immintrin.h> and -mavx2 -mfma inside a dedicated kernel unit;
/// execute() performs zero heap allocations, locks, or CPUID checks after init(N).
class Avx2Fft final : public IFftEngine {
public:
    static constexpr size_t kMaxFftSize = 65536;
    static constexpr size_t kSimdAlignment = AlignedFloatBuffer::kAlignment;

    explicit Avx2Fft(size_t initial_fft_size = 0);
    ~Avx2Fft() override = default;

    Avx2Fft(const Avx2Fft&) = delete;
    Avx2Fft& operator=(const Avx2Fft&) = delete;
    Avx2Fft(Avx2Fft&&) = delete;
    Avx2Fft& operator=(Avx2Fft&&) = delete;

    void init(size_t fft_size) override;
    void execute(const std::complex<float>* in, std::complex<float>* out) override;

    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] size_t auxiliary_memory_bytes() const noexcept override;

private:
    size_t fft_size_{0};
    std::array<uint32_t, 16> stage_tw_offset_{};
    std::vector<uint32_t> bit_rev_;
    AlignedFloatBuffer twiddles_re_;
    AlignedFloatBuffer twiddles_im_;
    AlignedFloatBuffer work_re_;
    AlignedFloatBuffer work_im_;
};

} // namespace sdr::dsp
