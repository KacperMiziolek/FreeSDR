#pragma once

#include "sdr/core/buffer_pool.hpp"
#include "sdr/core/bounded_queue.hpp"
#include "sdr/source/data_source.hpp"
#include "sdr/source/file_source.hpp"
#include "sdr/dsp/dsp_pipeline.hpp"
#include "sdr/dsp/fft_engine.hpp"
#include "sdr/telemetry/telemetry_registry.hpp"
#include "sdr/gui/triple_buffer.hpp"
#include "sdr/gui/gl_waterfall.hpp"
#include "sdr/gui/psd_plot.hpp"
#include "sdr/gui/control_panels.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace sdr::source {
class FileRecorder;
}

namespace sdr::gui {

struct AppConfig {
    double sample_rate{2'400'000.0};
    double center_freq{100'000'000.0};
    size_t fft_size{4096};
    sdr::dsp::WindowType window_type{sdr::dsp::WindowType::Hann};
    float ema_alpha{0.2f};
    sdr::dsp::FftEngineKind fft_engine{sdr::dsp::default_fft_engine_kind()};
    size_t queue_capacity{64};
    size_t pool_blocks{64};
};

/// Coordinates acquisition, DSP, recording, telemetry, and visualization state for the SDR viewer.
class SdrApp {
public:
    explicit SdrApp(const AppConfig& config = AppConfig{});
    ~SdrApp();

    SdrApp(const SdrApp&) = delete;
    SdrApp& operator=(const SdrApp&) = delete;
    SdrApp(SdrApp&&) = delete;
    SdrApp& operator=(SdrApp&&) = delete;

    bool start();
    void stop();
    bool switch_source(SourceSelection type, const std::string& extra_param = "");
    bool open_playback_file(const std::string& file_path);
    void set_playback_loop(bool loop);
    bool set_paused(bool paused);
    [[nodiscard]] bool is_paused() const noexcept;
    [[nodiscard]] sdr::source::WavHeaderInfo current_wav_header() const noexcept;

    /// Applies updated acquisition parameters; rejected while recording is active.
    bool reconfigure_acquisition(const sdr::source::SourceConfig& scfg);
    bool reconfigure_acquisition(double sample_rate, double center_freq, double gain = 0.0, bool auto_gain = true);

    bool reconfigure_dsp(size_t fft_size, sdr::dsp::WindowType win_type, float ema_alpha);

    /// Switches the FFT backend at runtime; returns false if creation or init fails.
    bool reconfigure_fft_engine(sdr::dsp::FftEngineKind kind);
    [[nodiscard]] std::string active_fft_engine_name() const;

    bool start_recording(const std::string& binary_path);
    void stop_recording();

    void report_error(std::string message, ErrorSeverity severity = ErrorSeverity::Error);
    void clear_error();
    [[nodiscard]] UiErrorStatus error_status() const;

    /// Finalizes any pending async recording abort and syncs UiState fields.
    void poll_async_errors();

    [[nodiscard]] uint64_t recording_bytes_written() const noexcept;

    /// Runs one visualization update; returns true if a new PSD frame was consumed.
    bool render_step();

    [[nodiscard]] bool is_running() const noexcept { return is_running_.load(); }
    [[nodiscard]] bool is_recording() const noexcept {
        return record_state_.load(std::memory_order_acquire) == RecordState::Active;
    }

    [[nodiscard]] GlWaterfall& waterfall() noexcept { return waterfall_; }
    [[nodiscard]] const GlWaterfall& waterfall() const noexcept { return waterfall_; }

    [[nodiscard]] PsdPlot& psd_plot() noexcept { return psd_plot_; }
    [[nodiscard]] const PsdPlot& psd_plot() const noexcept { return psd_plot_; }

    [[nodiscard]] ControlPanels& control_panels() noexcept { return control_panels_; }
    [[nodiscard]] const ControlPanels& control_panels() const noexcept { return control_panels_; }

    [[nodiscard]] sdr::telemetry::TelemetryRegistry& telemetry() noexcept { return *telemetry_; }
    [[nodiscard]] const sdr::telemetry::TelemetryRegistry& telemetry() const noexcept { return *telemetry_; }

private:
    enum class RecordState : uint8_t {
        Idle = 0,
        Active = 1,
        Aborted = 2
    };

    void sync_dsp_and_ui_config();
    void stop_locked();
    void finalize_recorder_locked();
    void finalize_aborted_recording_locked();
    void trigger_async_record_abort(const std::string& reason);
    void attach_source_error_callback(sdr::source::IDataSource& src);
    void dsp_worker_loop(std::stop_token st);
    void record_worker_loop(std::stop_token st);
    void on_acquisition_block(const sdr::core::SampleBlockPtr& block);

    AppConfig config_;
    std::atomic<bool> is_running_{false};
    std::atomic<RecordState> record_state_{RecordState::Idle};
    mutable std::mutex lifecycle_mutex_;

    // Leaf lock for error banner state (lock order: lifecycle_mutex_ -> error_mutex_).
    mutable std::mutex error_mutex_;
    UiErrorStatus error_status_{};
    uint64_t error_revision_{0};

    std::atomic<uint64_t> recording_bytes_written_{0};
    std::atomic<uint64_t> last_samples_acquired_{0};

    sdr::core::BufferPool pool_;
    sdr::core::BoundedQueue<sdr::core::SampleBlockPtr> dsp_queue_;
    sdr::core::BoundedQueue<sdr::core::SampleBlockPtr> record_queue_;
    std::shared_ptr<sdr::telemetry::TelemetryRegistry> telemetry_;
    LockFreeTripleBuffer<sdr::dsp::PsdFrame> triple_buffer_;

    std::unique_ptr<sdr::source::IDataSource> source_;
    std::unique_ptr<sdr::source::FileRecorder> recorder_;
    std::unique_ptr<sdr::dsp::DspPipeline> dsp_pipeline_;

    GlWaterfall waterfall_;
    PsdPlot psd_plot_;
    ControlPanels control_panels_;

    std::jthread dsp_thread_;
    std::jthread record_thread_;

    std::chrono::steady_clock::time_point last_fps_time_{};
    uint32_t frames_rendered_since_fps_{0};
};

} // namespace sdr::gui
