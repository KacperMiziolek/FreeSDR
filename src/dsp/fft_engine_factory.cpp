#include "sdr/dsp/fft_engine.hpp"
#include "sdr/dsp/avx2_fft.hpp"
#include "sdr/dsp/basic_fft.hpp"
#include "sdr/dsp/planned_scalar_fft.hpp"

#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
#include "sdr/dsp/fftw_engine.hpp"
#endif

#include <cctype>
#include <stdexcept>

namespace sdr::dsp {

namespace {

[[nodiscard]] std::string_view trim_ascii_whitespace(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' ||
            text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' ||
            text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

[[nodiscard]] bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

} // namespace

std::string_view to_string(FftEngineKind kind) noexcept {
    switch (kind) {
    case FftEngineKind::Basic:
        return "basic";
    case FftEngineKind::PlannedScalar:
        return "planned";
    case FftEngineKind::Avx2:
        return "avx2";
    case FftEngineKind::Fftw:
        return "fftw";
    }
    return "unknown";
}

FftEngineKind parse_fft_engine_kind(std::string_view text) {
    const std::string_view trimmed = trim_ascii_whitespace(text);
    if (ascii_iequals(trimmed, "basic")) {
        return FftEngineKind::Basic;
    }
    if (ascii_iequals(trimmed, "planned") ||
        ascii_iequals(trimmed, "planned_scalar") ||
        ascii_iequals(trimmed, "planned-scalar") ||
        ascii_iequals(trimmed, "plannedscalar")) {
        return FftEngineKind::PlannedScalar;
    }
    if (ascii_iequals(trimmed, "avx2") ||
        ascii_iequals(trimmed, "avx2_fma") ||
        ascii_iequals(trimmed, "avx2-fma") ||
        ascii_iequals(trimmed, "avx2fma")) {
        return FftEngineKind::Avx2;
    }
    if (ascii_iequals(trimmed, "fftw") ||
        ascii_iequals(trimmed, "fftw3") ||
        ascii_iequals(trimmed, "fftwf") ||
        ascii_iequals(trimmed, "fftw3f")) {
        return FftEngineKind::Fftw;
    }
    throw std::invalid_argument(
        "Unknown FFT engine kind: '" + std::string(text) +
        "'. Expected basic, planned, avx2, or fftw.");
}

FftEngineKind default_fft_engine_kind() noexcept {
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
    return FftEngineKind::Fftw;
#else
    return FftEngineKind::PlannedScalar;
#endif
}

std::shared_ptr<IFftEngine> create_fft_engine(FftEngineKind kind, size_t fft_size) {
    switch (kind) {
    case FftEngineKind::Basic:
        return std::make_shared<BasicFft>(fft_size);
    case FftEngineKind::PlannedScalar:
        return std::make_shared<PlannedScalarFft>(fft_size);
    case FftEngineKind::Avx2:
        if (!is_avx2_supported()) {
            throw std::runtime_error(
                "AVX2 FFT engine requested, but host CPU/OS lacks AVX2 + FMA + OSXSAVE support.");
        }
        return std::make_shared<Avx2Fft>(fft_size);
    case FftEngineKind::Fftw:
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
        return std::make_shared<FftwEngine>(fft_size);
#else
        throw std::runtime_error(
            "FFTW3 engine requested, but project was built with ENABLE_FFTW=OFF.");
#endif
    }
    throw std::invalid_argument("Unsupported FftEngineKind.");
}

} // namespace sdr::dsp
