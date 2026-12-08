#include "sdr/gui/app.hpp"
#include "sdr/dsp/avx2_fft.hpp"
#include "sdr/source/file_recorder.hpp"
#include "sdr/source/file_source.hpp"
#include "sdr/source/rtl_sdr_source.hpp"
#include "sdr/source/synthetic_source.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace sdr::gui {

SdrApp::SdrApp(const AppConfig& config)
    : config_(config),
      pool_(config.pool_blocks, sdr::core::SampleBlock::CAPACITY),
      dsp_queue_(config.queue_capacity),
      record_queue_(config.queue_capacity),
      telemetry_(std::make_shared<sdr::telemetry::TelemetryRegistry>()),
      waterfall_(config.fft_size, 512),
      last_fps_time_(std::chrono::steady_clock::now()) {

    if (config_.fft_engine == sdr::dsp::FftEngineKind::Avx2 && !sdr::dsp::is_avx2_supported()) {
        const auto info = sdr::dsp::query_avx2_support();
        auto fallback = sdr::dsp::default_fft_engine_kind();
        if (fallback == sdr::dsp::FftEngineKind::Avx2) {
            fallback = sdr::dsp::FftEngineKind::PlannedScalar;
        }
        config_.fft_engine = fallback;
        report_error(
            "AVX2 + FMA FFT engine is unavailable on this CPU/OS (CPUID AVX=" +
                std::to_string(info.cpuid_avx ? 1 : 0) +
                ", AVX2=" + std::to_string(info.cpuid_avx2 ? 1 : 0) +
                ", FMA=" + std::to_string(info.cpuid_fma ? 1 : 0) +
                ", OSXSAVE=" + std::to_string(info.cpuid_osxsave ? 1 : 0) +
                ", XGETBV_YMM=" + std::to_string(info.xgetbv_xmm_ymm ? 1 : 0) +
                "); falling back to " +
                std::string(ControlPanels::fft_engine_display_name(fallback)) + ".",
            ErrorSeverity::Warning);
    }

    sdr::dsp::DspConfig dsp_cfg{
        config_.fft_size,
        config_.sample_rate,
        config_.center_freq,
        config_.window_type,
        config_.ema_alpha
    };
    auto fft_engine = sdr::dsp::create_fft_engine(config_.fft_engine, config_.fft_size);
    dsp_pipeline_ = std::make_unique<sdr::dsp::DspPipeline>(std::move(fft_engine), dsp_cfg);
    dsp_pipeline_->set_telemetry_registry(telemetry_);
    sync_dsp_and_ui_config();

    switch_source(SourceSelection::SyntheticTone);
    control_panels_.state().error_status = error_status();
}

SdrApp::~SdrApp() {
    stop();
}

void SdrApp::report_error(std::string message, ErrorSeverity severity) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    ++error_revision_;
    if (severity == ErrorSeverity::None) {
        error_status_.severity = ErrorSeverity::None;
        error_status_.message.clear();
        error_status_.revision = error_revision_;
        return;
    }
    if (message.empty()) {
        message = "Unknown error.";
    }
    error_status_.severity = severity;
    error_status_.message = std::move(message);
    error_status_.revision = error_revision_;
}

void SdrApp::clear_error() {
    std::lock_guard<std::mutex> lock(error_mutex_);
    ++error_revision_;
    error_status_.severity = ErrorSeverity::None;
    error_status_.message.clear();
    error_status_.revision = error_revision_;
}

UiErrorStatus SdrApp::error_status() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return error_status_;
}

void SdrApp::poll_async_errors() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    finalize_aborted_recording_locked();
    auto& ui = control_panels_.state();
    ui.is_recording = (record_state_.load(std::memory_order_acquire) == RecordState::Active);
    ui.recording_bytes_written = recording_bytes_written_.load(std::memory_order_relaxed);
    ui.error_status = error_status();
}

uint64_t SdrApp::recording_bytes_written() const noexcept {
    return recording_bytes_written_.load(std::memory_order_relaxed);
}

void SdrApp::attach_source_error_callback(sdr::source::IDataSource& src) {
    src.set_error_callback([this](const std::string& msg) {
        report_error(msg, ErrorSeverity::Error);
    });
}

void SdrApp::trigger_async_record_abort(const std::string& reason) {
    RecordState expected = RecordState::Active;
    if (record_state_.compare_exchange_strong(
            expected, RecordState::Aborted,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        report_error(reason, ErrorSeverity::Error);
    }
}

void SdrApp::finalize_recorder_locked() {
    if (recorder_) {
        const bool had_error_before = recorder_->has_error();
        if (had_error_before && !recorder_->last_error().empty()) {
            report_error("Recording stopped with disk error: " + recorder_->last_error(),
                         ErrorSeverity::Error);
        }
        recorder_->stop();
        if (!had_error_before && recorder_->has_error()) {
            telemetry_->record_io_error();
            const std::string detail = recorder_->last_error();
            report_error(
                !detail.empty() ? ("Recording stopped with disk error: " + detail)
                                : "Recording stopped with disk flush/close I/O error.",
                ErrorSeverity::Error);
        }
        recording_bytes_written_.store(recorder_->bytes_written(), std::memory_order_relaxed);
        control_panels_.state().recording_bytes_written =
            recording_bytes_written_.load(std::memory_order_relaxed);
    }
    control_panels_.state().error_status = error_status();
}

void SdrApp::finalize_aborted_recording_locked() {
    if (record_state_.load(std::memory_order_acquire) != RecordState::Aborted) {
        return;
    }

    control_panels_.state().is_recording = false;

    if (record_thread_.joinable()) {
        record_thread_.request_stop();
        record_queue_.clear();
        record_thread_.join();
    } else {
        record_queue_.clear();
    }

    if (recorder_) {
        recorder_->set_error(true);
        recorder_->stop();
        recording_bytes_written_.store(recorder_->bytes_written(), std::memory_order_relaxed);
        control_panels_.state().recording_bytes_written =
            recording_bytes_written_.load(std::memory_order_relaxed);
    }

    record_state_.store(RecordState::Idle, std::memory_order_release);
}

void SdrApp::sync_dsp_and_ui_config() {
    auto& ui = control_panels_.state();
    ui.sample_rate_hz = config_.sample_rate;
    ui.center_freq_hz = config_.center_freq;
    ui.fft_size = config_.fft_size;
    ui.window_type = config_.window_type;
    ui.ema_alpha = config_.ema_alpha;
    ui.fft_engine = config_.fft_engine;

    if (dsp_pipeline_) {
        sdr::dsp::DspConfig dsp_cfg{
            config_.fft_size,
            config_.sample_rate,
            config_.center_freq,
            config_.window_type,
            config_.ema_alpha
        };
        dsp_pipeline_->configure(dsp_cfg);
    }
}

bool SdrApp::switch_source(SourceSelection type, const std::string& extra_param) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);

    if (is_running_.load(std::memory_order_acquire)) {
        report_error("Stop streaming before switching the signal source.", ErrorSeverity::Warning);
        control_panels_.state().error_status = error_status();
        return false;
    }

    finalize_aborted_recording_locked();
    if (record_state_.load(std::memory_order_acquire) == RecordState::Active) {
        report_error("Cannot switch signal source while recording is active (parameters locked).",
                     ErrorSeverity::Warning);
        control_panels_.state().error_status = error_status();
        return false;
    }

    sdr::source::SourceConfig scfg;
    scfg.sample_rate = config_.sample_rate;
    scfg.center_freq = config_.center_freq;
    scfg.gain = control_panels_.state().gain_db;
    scfg.auto_gain = control_panels_.state().auto_gain;

    bool explicit_open_failed = false;

    switch (type) {
        case SourceSelection::SyntheticTone: {
            auto src = std::make_unique<sdr::source::SyntheticSource>(nullptr, scfg);
            attach_source_error_callback(*src);
            src->set_signal_type(sdr::source::SyntheticSignalType::SingleTone);
            src->set_tone_frequency(100'000.0);
            source_ = std::move(src);
            break;
        }
        case SourceSelection::SyntheticDualTone: {
            auto src = std::make_unique<sdr::source::SyntheticSource>(nullptr, scfg);
            attach_source_error_callback(*src);
            src->set_signal_type(sdr::source::SyntheticSignalType::DualTone);
            src->set_dual_tone_frequencies(100'000.0, -250'000.0);
            source_ = std::move(src);
            break;
        }
        case SourceSelection::SyntheticNoise: {
            auto src = std::make_unique<sdr::source::SyntheticSource>(nullptr, scfg);
            attach_source_error_callback(*src);
            src->set_signal_type(sdr::source::SyntheticSignalType::GaussianNoise);
            source_ = std::move(src);
            break;
        }
        case SourceSelection::FileReplay: {
            const std::string path = extra_param.empty() ? control_panels_.state().playback_file_path : extra_param;
            auto src = std::make_unique<sdr::source::FileSource>(nullptr, scfg);
            attach_source_error_callback(*src);
            if (!path.empty()) {
                if (src->open(path)) {
                    control_panels_.state().playback_file_path = path;
                    const auto file_cfg = src->config();
                    config_.sample_rate = file_cfg.sample_rate;
                    config_.center_freq = file_cfg.center_freq;
                    sync_dsp_and_ui_config();
                    psd_plot_.reset_peak_hold();
                } else {
                    const std::string src_err = src->last_error();
                    const std::string msg = !src_err.empty()
                        ? src_err
                        : ("FileSource failed to open file: " + path);
                    std::cerr << "[Warning] " << msg << "\n";
                    report_error(msg, ErrorSeverity::Error);
                    if (!extra_param.empty()) {
                        explicit_open_failed = true;
                    }
                }
            }
            src->set_loop(control_panels_.state().playback_loop);
            source_ = std::move(src);
            break;
        }
        case SourceSelection::RtlSdrHardware: {
            auto src = std::make_unique<sdr::source::RtlSdrSource>(nullptr, scfg);
            attach_source_error_callback(*src);
            source_ = std::move(src);
            break;
        }
    }

    control_panels_.state().source_type = type;
    control_panels_.state().error_status = error_status();
    return !explicit_open_failed;
}

bool SdrApp::open_playback_file(const std::string& file_path) {
    const size_t first = file_path.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        report_error("Playback failed: file path cannot be empty.", ErrorSeverity::Error);
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        control_panels_.state().error_status = error_status();
        return false;
    }

    if (is_recording()) {
        report_error("Cannot load playback file while recording is active (parameters locked).",
                     ErrorSeverity::Warning);
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        control_panels_.state().error_status = error_status();
        return false;
    }

    const bool was_running = is_running_.load(std::memory_order_acquire);
    if (was_running) {
        stop();
    }

    {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        control_panels_.state().playback_file_path = file_path;
    }

    if (!switch_source(SourceSelection::FileReplay, file_path)) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        auto* file_src = dynamic_cast<sdr::source::FileSource*>(source_.get());
        if (!file_src || !file_src->is_open()) {
            const std::string src_err = file_src ? file_src->last_error() : "";
            report_error(!src_err.empty() ? src_err : ("Failed to open playback file: " + file_path),
                         ErrorSeverity::Error);
            control_panels_.state().error_status = error_status();
            return false;
        }
    }

    if (was_running) {
        return start();
    }
    return true;
}

void SdrApp::set_playback_loop(bool loop) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    control_panels_.state().playback_loop = loop;
    if (auto* file_src = dynamic_cast<sdr::source::FileSource*>(source_.get())) {
        file_src->set_loop(loop);
    }
}

bool SdrApp::set_paused(bool paused) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (!source_ || !is_running_.load(std::memory_order_acquire)) {
        return false;
    }
    bool ok = paused ? source_->pause() : source_->resume();
    if (ok) {
        control_panels_.state().is_playback_paused = paused;
    }
    return ok;
}

bool SdrApp::is_paused() const noexcept {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    return source_ ? source_->is_paused() : false;
}

sdr::source::WavHeaderInfo SdrApp::current_wav_header() const noexcept {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (const auto* file_src = dynamic_cast<const sdr::source::FileSource*>(source_.get())) {
        return file_src->wav_header();
    }
    return sdr::source::WavHeaderInfo{};
}

bool SdrApp::reconfigure_acquisition(const sdr::source::SourceConfig& scfg) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);

    finalize_aborted_recording_locked();
    if (record_state_.load(std::memory_order_acquire) == RecordState::Active) {
        report_error("Acquisition parameters are locked while recording is active.", ErrorSeverity::Warning);
        control_panels_.state().error_status = error_status();
        return false;
    }

    std::string err;
    if (!ControlPanels::validate_acquisition_params(scfg.sample_rate, scfg.center_freq, err)) {
        report_error(err, ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }
    if (!std::isfinite(scfg.gain)) {
        report_error("Invalid gain value: must be finite.", ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }

    if (source_) {
        if (!source_->configure(scfg)) {
            const std::string src_err = source_->last_error();
            report_error(!src_err.empty() ? src_err : "Failed to configure active signal source.",
                         ErrorSeverity::Error);
            control_panels_.state().error_status = error_status();
            return false;
        }
    }

    config_.sample_rate = scfg.sample_rate;
    config_.center_freq = scfg.center_freq;
    control_panels_.state().gain_db = scfg.gain;
    control_panels_.state().auto_gain = scfg.auto_gain;
    sync_dsp_and_ui_config();

    return true;
}

bool SdrApp::reconfigure_acquisition(double sample_rate, double center_freq, double gain, bool auto_gain) {
    sdr::source::SourceConfig scfg;
    scfg.sample_rate = sample_rate;
    scfg.center_freq = center_freq;
    scfg.gain = gain;
    scfg.auto_gain = auto_gain;
    return reconfigure_acquisition(scfg);
}

bool SdrApp::reconfigure_dsp(size_t fft_size, sdr::dsp::WindowType win_type, float ema_alpha) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);

    std::string err;
    if (!ControlPanels::validate_dsp_params(fft_size, ema_alpha, config_.fft_engine, err)) {
        report_error(err, ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }

    if (dsp_pipeline_) {
        sdr::dsp::DspConfig candidate_cfg{
            fft_size,
            config_.sample_rate,
            config_.center_freq,
            win_type,
            ema_alpha
        };
        try {
            dsp_pipeline_->configure(candidate_cfg);
        } catch (const std::exception& e) {
            report_error(std::string("DSP reconfiguration failed: ") + e.what(), ErrorSeverity::Error);
            control_panels_.state().error_status = error_status();
            return false;
        }
    }

    config_.fft_size = fft_size;
    config_.window_type = win_type;
    config_.ema_alpha = ema_alpha;

    auto& ui = control_panels_.state();
    ui.fft_size = config_.fft_size;
    ui.window_type = config_.window_type;
    ui.ema_alpha = config_.ema_alpha;

    waterfall_.resize(fft_size, waterfall_.height());
    psd_plot_.reset_peak_hold();

    return true;
}

bool SdrApp::reconfigure_fft_engine(sdr::dsp::FftEngineKind kind) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);

    if (!dsp_pipeline_) {
        return false;
    }

    if (kind == config_.fft_engine) {
        control_panels_.state().fft_engine = kind;
        return true;
    }

    if (kind == sdr::dsp::FftEngineKind::Avx2 && !sdr::dsp::is_avx2_supported()) {
        report_error("AVX2 + FMA FFT engine is unavailable on this CPU/OS; keeping " +
                         dsp_pipeline_->active_fft_engine_name() + ".",
                     ErrorSeverity::Warning);
        control_panels_.state().fft_engine = config_.fft_engine;
        control_panels_.state().error_status = error_status();
        return false;
    }

    try {
        auto new_engine = sdr::dsp::create_fft_engine(kind, config_.fft_size);
        dsp_pipeline_->set_fft_engine(std::move(new_engine));
        config_.fft_engine = kind;
        control_panels_.state().fft_engine = kind;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Warning] Failed to reconfigure FFT engine: " << e.what() << "\n";
        report_error(std::string("Failed to switch FFT engine: ") + e.what(), ErrorSeverity::Error);
        control_panels_.state().fft_engine = config_.fft_engine;
        control_panels_.state().error_status = error_status();
        return false;
    }
}

std::string SdrApp::active_fft_engine_name() const {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (dsp_pipeline_) {
        return dsp_pipeline_->active_fft_engine_name();
    }
    return "None";
}

bool SdrApp::start() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    finalize_aborted_recording_locked();

    if (is_running_.load(std::memory_order_acquire)) {
        return true;
    }

    if (!source_) {
        report_error("Cannot start acquisition: no signal source is configured.", ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }

    dsp_pipeline_->reset();
    dsp_queue_.clear();
    record_queue_.clear();
    psd_plot_.reset_peak_hold();
    telemetry_->reset();
    last_samples_acquired_.store(0, std::memory_order_relaxed);
    last_fps_time_ = std::chrono::steady_clock::now();
    frames_rendered_since_fps_ = 0;

    is_running_.store(true, std::memory_order_release);
    control_panels_.state().is_acquisition_running = true;

    dsp_thread_ = std::jthread([this](std::stop_token st) {
        dsp_worker_loop(st);
    });

    if (record_state_.load(std::memory_order_acquire) == RecordState::Active) {
        record_thread_ = std::jthread([this](std::stop_token st) {
            record_worker_loop(st);
        });
    }

    bool started = source_->start([this](sdr::core::SampleBlockPtr block) {
        on_acquisition_block(block);
    });

    if (!started) {
        const std::string src_err = source_->last_error();
        stop_locked();
        report_error(!src_err.empty() ? src_err : "Failed to start acquisition source.", ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }

    last_fps_time_ = std::chrono::steady_clock::now();
    frames_rendered_since_fps_ = 0;

    return true;
}

void SdrApp::stop() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    stop_locked();
}

void SdrApp::stop_locked() {
    finalize_aborted_recording_locked();

    if (!is_running_.load(std::memory_order_acquire)) {
        return;
    }

    is_running_.store(false, std::memory_order_release);
    control_panels_.state().is_acquisition_running = false;

    // Stop source first so no new blocks arrive while draining queues.
    if (source_) {
        source_->stop();
    }

    if (dsp_thread_.joinable()) {
        dsp_thread_.request_stop();
        dsp_queue_.clear(); // Unblock waiting pops.
        dsp_thread_.join();
    }

    RecordState expected = RecordState::Active;
    if (record_state_.compare_exchange_strong(
            expected, RecordState::Idle,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        control_panels_.state().is_recording = false;
        if (record_thread_.joinable()) {
            record_thread_.request_stop();
            record_thread_.join();
        }
        record_queue_.clear();
        finalize_recorder_locked();
    } else {
        finalize_aborted_recording_locked();
        control_panels_.state().error_status = error_status();
    }
}

bool SdrApp::start_recording(const std::string& binary_path) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    finalize_aborted_recording_locked();

    if (record_state_.load(std::memory_order_acquire) == RecordState::Active) {
        report_error("Recording is already active.", ErrorSeverity::Warning);
        control_panels_.state().error_status = error_status();
        return false;
    }

    std::string path_err;
    if (!ControlPanels::validate_recording_path(binary_path, path_err)) {
        report_error("Recording failed: " + path_err, ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        return false;
    }

    sdr::source::SourceConfig scfg;
    scfg.sample_rate = config_.sample_rate;
    scfg.center_freq = config_.center_freq;
    scfg.gain = control_panels_.state().gain_db;
    scfg.auto_gain = control_panels_.state().auto_gain;

    record_queue_.clear();
    recording_bytes_written_.store(0, std::memory_order_relaxed);

    recorder_ = std::make_unique<sdr::source::FileRecorder>();
    if (!recorder_->start(binary_path, scfg)) {
        const std::string rec_err = recorder_->last_error();
        report_error(!rec_err.empty() ? rec_err : ("Failed to start recording to: " + binary_path),
                     ErrorSeverity::Error);
        control_panels_.state().error_status = error_status();
        recorder_.reset();
        return false;
    }

    record_state_.store(RecordState::Active, std::memory_order_release);
    control_panels_.state().is_recording = true;
    control_panels_.state().record_file_path = binary_path;
    control_panels_.state().recording_bytes_written = 0;

    if (is_running_.load(std::memory_order_acquire) && !record_thread_.joinable()) {
        record_thread_ = std::jthread([this](std::stop_token st) {
            record_worker_loop(st);
        });
    }

    return true;
}

void SdrApp::stop_recording() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);

    RecordState expected = RecordState::Active;
    if (!record_state_.compare_exchange_strong(
            expected, RecordState::Idle,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        finalize_aborted_recording_locked();
        control_panels_.state().is_recording = false;
        control_panels_.state().error_status = error_status();
        return;
    }

    control_panels_.state().is_recording = false;

    if (record_thread_.joinable()) {
        record_thread_.request_stop();
        record_thread_.join();
    }
    record_queue_.clear();

    finalize_recorder_locked();
}

void SdrApp::on_acquisition_block(const sdr::core::SampleBlockPtr& block) {
    if (!is_running_.load(std::memory_order_relaxed) || !block) {
        return;
    }

    telemetry_->record_samples_acquired(block->complex_sample_count());

    if (!dsp_queue_.try_push(block)) {
        telemetry_->record_block_dropped_dsp();
    }

    if (record_state_.load(std::memory_order_acquire) == RecordState::Active) {
        if (!record_queue_.try_push(block)) {
            telemetry_->record_block_dropped_record();
            trigger_async_record_abort(
                "Recording stopped automatically: record queue overflow (disk I/O could not keep up; block dropped).");
        }
    }

    telemetry_->update_queue_fill(
        static_cast<uint32_t>(dsp_queue_.size()),
        static_cast<uint32_t>(record_queue_.size())
    );
}

void SdrApp::dsp_worker_loop(std::stop_token st) {
    sdr::core::SampleBlockPtr block;
    while (!st.stop_requested()) {
        if (dsp_queue_.pop_wait(block, st)) {
            if (block) {
                dsp_pipeline_->process_block(block, [this](const sdr::dsp::PsdFrame& frame) {
                    triple_buffer_.publish(frame);
                });
            }
        }
    }
}

void SdrApp::record_worker_loop(std::stop_token st) {
    sdr::core::SampleBlockPtr block;
    while (record_state_.load(std::memory_order_acquire) != RecordState::Aborted &&
           record_queue_.pop_wait(block, st)) {
        if (record_state_.load(std::memory_order_acquire) == RecordState::Aborted) {
            break;
        }
        if (block && recorder_) {
            recorder_->write_block(block);
            recording_bytes_written_.store(recorder_->bytes_written(), std::memory_order_relaxed);
            if (recorder_->has_error()) {
                telemetry_->record_io_error();
                const std::string detail = recorder_->last_error();
                trigger_async_record_abort(
                    !detail.empty() ? ("Recording stopped automatically: " + detail)
                                    : "Recording stopped automatically: disk write I/O error.");
                break;
            }
        }
    }
}

bool SdrApp::render_step() {
    poll_async_errors();

    frames_rendered_since_fps_++;
    auto now = std::chrono::steady_clock::now();
    auto elapsed_ms = std::chrono::duration<float, std::milli>(now - last_fps_time_).count();

    if (elapsed_ms >= 500.0f) {
        float fps = (static_cast<float>(frames_rendered_since_fps_) * 1000.0f) / elapsed_ms;
        telemetry_->update_rendering_fps(fps);
        frames_rendered_since_fps_ = 0;

        const uint64_t current_samples = telemetry_->data().samples_acquired.load(std::memory_order_relaxed);
        const float dt_sec = elapsed_ms / 1000.0f;
        const uint64_t last_samples = last_samples_acquired_.exchange(current_samples, std::memory_order_relaxed);
        const float sps = (current_samples >= last_samples && dt_sec > 0.0f)
            ? static_cast<float>(current_samples - last_samples) / dt_sec
            : 0.0f;
        telemetry_->update_throughput(sps);

        last_fps_time_ = now;
    }

    if (triple_buffer_.update_read()) {
        const auto& frame = triple_buffer_.read_buffer();
        psd_plot_.update(frame);
        waterfall_.set_range(control_panels_.state().waterfall_min_db, control_panels_.state().waterfall_max_db);
        waterfall_.set_colormap(control_panels_.state().colormap);
        waterfall_.push_row(frame.power_dbfs_hz);
        return true;
    } else {
        telemetry_->record_frame_skipped_gui();
        return false;
    }
}

} // namespace sdr::gui
