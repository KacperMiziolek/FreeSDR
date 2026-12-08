#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace sdr::dsp {

/// Abstract interface for 1D forward complex-to-complex FFT execution.
///
/// Computes unnormalized X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2*pi*k*n / N)
/// in natural frequency order k = 0..N-1 on non-overlapping input and output arrays.
/// Implementations must perform zero heap allocations, locks, or logging in execute().
class IFftEngine {
public:
    virtual ~IFftEngine() = default;

    /// Initializes or reconfigures the plan for fft_size (power of two in [1, 65536] for custom engines).
    virtual void init(size_t fft_size) = 0;

    /// Executes the forward transform from in to non-overlapping out.
    virtual void execute(const std::complex<float>* in, std::complex<float>* out) = 0;

    [[nodiscard]] virtual std::string name() const noexcept = 0;

    /// Approximate heap memory held by precomputed tables and scratch buffers in bytes.
    [[nodiscard]] virtual size_t auxiliary_memory_bytes() const noexcept {
        return 0;
    }
};

enum class FftEngineKind {
    Basic,
    PlannedScalar,
    Avx2,
    Fftw
};

[[nodiscard]] std::string_view to_string(FftEngineKind kind) noexcept;

/// Parses "basic", "planned", "planned_scalar", "avx2", or "fftw" (case-insensitive);
/// throws std::invalid_argument on unknown input.
[[nodiscard]] FftEngineKind parse_fft_engine_kind(std::string_view text);

/// Returns Fftw when SDR_ENABLE_FFTW=1, or PlannedScalar otherwise.
[[nodiscard]] FftEngineKind default_fft_engine_kind() noexcept;

/// Instantiates an FFT engine; fft_size == 0 defers planning until init(N).
/// Throws std::invalid_argument on invalid fft_size, or std::runtime_error if the backend is unavailable.
[[nodiscard]] std::shared_ptr<IFftEngine> create_fft_engine(FftEngineKind kind,
                                                            size_t fft_size = 4096);

} // namespace sdr::dsp
