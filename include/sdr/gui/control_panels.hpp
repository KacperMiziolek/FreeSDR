#pragma once

#include "sdr/dsp/dsp_pipeline.hpp"
#include "sdr/dsp/fft_engine.hpp"
#include "sdr/telemetry/telemetry_registry.hpp"
#include "sdr/gui/gl_waterfall.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace sdr::gui {

enum class SourceSelection {
    SyntheticTone,
    SyntheticDualTone,
    SyntheticNoise,
    FileReplay,
    RtlSdrHardware
};

enum class ErrorSeverity {
    None,
    Warning,
    Error
};

struct UiErrorStatus {
    ErrorSeverity severity{ErrorSeverity::None};
    std::string message;
    uint64_t revision{0};

    [[nodiscard]] bool has_error() const noexcept {
        return severity != ErrorSeverity::None && !message.empty();
    }
};

struct UiState {
    SourceSelection source_type{SourceSelection::SyntheticTone};
    double center_freq_hz{100'000'000.0};
    double sample_rate_hz{2'400'000.0};
    double gain_db{0.0};
    bool auto_gain{true};

    size_t fft_size{4096};
    sdr::dsp::WindowType window_type{sdr::dsp::WindowType::Hann};
    float ema_alpha{0.2f};
    sdr::dsp::FftEngineKind fft_engine{sdr::dsp::default_fft_engine_kind()};

    bool is_acquisition_running{false};
    bool is_recording{false};
    std::string record_file_path{"recording.iq"};
    uint64_t recording_bytes_written{0};

    std::string playback_file_path{""};
    bool playback_loop{true};
    bool is_playback_paused{false};

    float waterfall_min_db{-140.0f};
    float waterfall_max_db{-20.0f};
    ColormapType colormap{ColormapType::Turbo};

    UiErrorStatus error_status{};
};

/// UI state model, parameter validation rules, and telemetry formatting.
class ControlPanels {
public:
    ControlPanels();
    ~ControlPanels() = default;

    [[nodiscard]] UiState& state() noexcept { return state_; }
    [[nodiscard]] const UiState& state() const noexcept { return state_; }

    /// Locked while recording is active so sample rate and center frequency stay constant.
    [[nodiscard]] bool can_tune_acquisition() const noexcept {
        return !state_.is_recording;
    }

    [[nodiscard]] static std::string_view fft_engine_display_name(sdr::dsp::FftEngineKind kind) noexcept;

    [[nodiscard]] static bool validate_acquisition_params(double sample_rate_hz,
                                                          double center_freq_hz,
                                                          std::string& error_out);

    [[nodiscard]] static bool validate_dsp_params(size_t fft_size,
                                                  float ema_alpha,
                                                  sdr::dsp::FftEngineKind engine,
                                                  std::string& error_out);

    [[nodiscard]] static bool validate_waterfall_range(float min_db,
                                                       float max_db,
                                                       std::string& error_out);

    [[nodiscard]] static bool validate_recording_path(const std::string& path,
                                                      std::string& error_out);

    [[nodiscard]] static std::string format_error_status(const UiErrorStatus& status);

    [[nodiscard]] std::string format_status_summary(const sdr::telemetry::TelemetryRegistry& registry) const;

private:
    UiState state_;
};

} // namespace sdr::gui
