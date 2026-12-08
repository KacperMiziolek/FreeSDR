#include "sdr/gui/control_panels.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace sdr::gui {

ControlPanels::ControlPanels() = default;

std::string_view ControlPanels::fft_engine_display_name(sdr::dsp::FftEngineKind kind) noexcept {
    switch (kind) {
        case sdr::dsp::FftEngineKind::Basic:
            return "Basic Radix-2 DIT (Scalar)";
        case sdr::dsp::FftEngineKind::PlannedScalar:
            return "Planned Scalar Radix-2 DIT (SoA)";
        case sdr::dsp::FftEngineKind::Avx2:
            return "AVX2 + FMA Radix-2 DIT (SoA)";
        case sdr::dsp::FftEngineKind::Fftw:
            return "FFTW3 Single-Precision (fftwf)";
    }
    return "Unknown";
}

bool ControlPanels::validate_acquisition_params(double sample_rate_hz,
                                              double center_freq_hz,
                                              std::string& error_out) {
    if (!std::isfinite(sample_rate_hz) || sample_rate_hz <= 0.0) {
        error_out = "Invalid sample rate: must be a finite value greater than 0 Hz.";
        return false;
    }
    if (!std::isfinite(center_freq_hz) || center_freq_hz < 0.0) {
        error_out = "Invalid center frequency: must be a finite value >= 0 Hz.";
        return false;
    }
    error_out.clear();
    return true;
}

bool ControlPanels::validate_dsp_params(size_t fft_size,
                                      float ema_alpha,
                                      sdr::dsp::FftEngineKind engine,
                                      std::string& error_out) {
    if (fft_size == 0) {
        error_out = "Invalid FFT size: must be greater than 0.";
        return false;
    }
    if (engine != sdr::dsp::FftEngineKind::Fftw) {
        const bool is_pow2 = (fft_size & (fft_size - 1)) == 0;
        if (!is_pow2 || fft_size > 65536) {
            error_out = "Invalid FFT size (" + std::to_string(fft_size) +
                        "): custom FFT engines require a power of two in [1, 65536].";
            return false;
        }
    }
    if (!std::isfinite(ema_alpha) || ema_alpha <= 0.0f || ema_alpha > 1.0f) {
        error_out = "Invalid EMA averaging alpha: must be a finite value in (0.0, 1.0].";
        return false;
    }
    error_out.clear();
    return true;
}

bool ControlPanels::validate_waterfall_range(float min_db,
                                           float max_db,
                                           std::string& error_out) {
    if (!std::isfinite(min_db) || !std::isfinite(max_db) || min_db >= max_db) {
        error_out = "Invalid waterfall dBFS range: minimum must be finite and strictly less than maximum.";
        return false;
    }
    error_out.clear();
    return true;
}

bool ControlPanels::validate_recording_path(const std::string& path,
                                          std::string& error_out) {
    const size_t first = path.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        error_out = "Target .iq recording path cannot be empty.";
        return false;
    }
    error_out.clear();
    return true;
}

std::string ControlPanels::format_error_status(const UiErrorStatus& status) {
    if (!status.has_error()) {
        return "";
    }
    const char* prefix = (status.severity == ErrorSeverity::Warning) ? "[WARNING] " : "[ERROR] ";
    return std::string(prefix) + status.message;
}

namespace {

std::string format_telemetry_hud(const sdr::telemetry::TelemetryRegistry& registry,
                               std::string_view fft_engine_name) {
    const auto& d = registry.data();

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);
    ss << "[Telemetry HUD]\n";
    ss << "  Rendering FPS:         " << d.rendering_fps.load(std::memory_order_relaxed) << " fps\n";
    ss << "  Input Throughput:      " << (d.input_throughput_sps.load(std::memory_order_relaxed) / 1e6f) << " Msps\n";
    ss << "  DSP Frame Time:        " << d.dsp_frame_time_us.load(std::memory_order_relaxed) << " us\n";
    ss << "    Normalization:       " << d.dsp_normalization_us.load(std::memory_order_relaxed) << " us\n";
    ss << "    Framer:              " << d.dsp_framer_us.load(std::memory_order_relaxed) << " us\n";
    ss << "    Windowing:           " << d.dsp_windowing_us.load(std::memory_order_relaxed) << " us\n";
    ss << "    FFT Compute:         " << d.dsp_fft_time_us.load(std::memory_order_relaxed) << " us\n";
    ss << "    PSD / EMA:           " << d.dsp_psd_ema_us.load(std::memory_order_relaxed) << " us\n";
    ss << "  Active FFT Engine:     " << fft_engine_name << "\n";
    ss << "  DSP Queue Fill:        " << d.dsp_queue_fill.load(std::memory_order_relaxed) << "\n";
    ss << "  Record Queue Fill:     " << d.record_queue_fill.load(std::memory_order_relaxed) << "\n";
    ss << "  Blocks Dropped (DSP):  " << d.blocks_dropped_dsp.load(std::memory_order_relaxed) << "\n";
    ss << "  Blocks Dropped (Rec):  " << d.blocks_dropped_record.load(std::memory_order_relaxed) << "\n";
    ss << "  Frames Skipped (GUI):  " << d.frames_skipped_gui.load(std::memory_order_relaxed) << "\n";
    ss << "  Record I/O Errors:     " << d.io_errors_record.load(std::memory_order_relaxed) << "\n";

    return ss.str();
}

} // namespace

std::string ControlPanels::format_status_summary(const sdr::telemetry::TelemetryRegistry& registry) const {
    std::ostringstream ss;
    ss << "========================================================================\n";
    ss << "                    SDR Desktop Control Status                          \n";
    ss << "========================================================================\n";
    ss << " Acquisition: " << (state_.is_acquisition_running ? "RUNNING" : "STOPPED") << "\n";
    ss << " Center Freq: " << (state_.center_freq_hz / 1e6) << " MHz | Sample Rate: "
       << (state_.sample_rate_hz / 1e6) << " Msps\n";
    ss << " FFT Size:    " << state_.fft_size << " | Window: ";

    switch (state_.window_type) {
        case sdr::dsp::WindowType::Rectangular: ss << "Rectangular"; break;
        case sdr::dsp::WindowType::Hann:        ss << "Hann"; break;
        case sdr::dsp::WindowType::Hamming:     ss << "Hamming"; break;
        case sdr::dsp::WindowType::Blackman:    ss << "Blackman"; break;
    }
    ss << " | EMA Alpha: " << state_.ema_alpha << " | Colormap: ";
    switch (state_.colormap) {
        case ColormapType::Turbo:     ss << "Turbo"; break;
        case ColormapType::Viridis:   ss << "Viridis"; break;
        case ColormapType::Inferno:   ss << "Inferno"; break;
        case ColormapType::Grayscale: ss << "Grayscale"; break;
    }
    ss << "\n";

    ss << " Recording:   " << (state_.is_recording ? "ACTIVE" : "INACTIVE");
    if (state_.is_recording) {
        ss << " -> " << state_.record_file_path << " (Parameters LOCKED)";
    }
    ss << "\n";

    if (state_.error_status.has_error()) {
        ss << " Status:      " << format_error_status(state_.error_status) << "\n";
    }

    ss << "------------------------------------------------------------------------\n";
    ss << format_telemetry_hud(registry, fft_engine_display_name(state_.fft_engine));
    ss << "========================================================================\n";

    return ss.str();
}

} // namespace sdr::gui
