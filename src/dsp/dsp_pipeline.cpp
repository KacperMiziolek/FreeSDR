#include "sdr/dsp/dsp_pipeline.hpp"
#include "sdr/dsp/planned_scalar_fft.hpp"
#include "sdr/telemetry/stage_timer.hpp"

#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
#include "sdr/dsp/fftw_engine.hpp"
#endif

#include <stdexcept>

namespace sdr::dsp {

DspPipeline::DspPipeline(std::shared_ptr<IFftEngine> fft_engine, const DspConfig& config)
    : config_(config), fft_engine_(std::move(fft_engine)), framer_(config.fft_size) {
    if (!fft_engine_) {
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
        fft_engine_ = std::make_shared<FftwEngine>(config_.fft_size);
#else
        fft_engine_ = std::make_shared<PlannedScalarFft>(config_.fft_size);
#endif
    }
    update_window_and_engine();
}

void DspPipeline::update_window_and_engine() {
    fft_engine_->init(config_.fft_size);
    framer_.set_frame_size(config_.fft_size);
    generate_window(config_.window_type, config_.fft_size, window_weights_, window_s2_);

    windowed_scratch_.resize(config_.fft_size);
    fft_out_scratch_.resize(config_.fft_size);
    psd_linear_scratch_.resize(config_.fft_size);
    out_frame_scratch_.power_dbfs_hz.resize(config_.fft_size);
    ema_history_.clear();
    first_frame_ = true;
}

void DspPipeline::configure(const DspConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool size_or_win_changed = (config.fft_size != config_.fft_size) ||
                                     (config.window_type != config_.window_type);
    if (size_or_win_changed) {
        if (config.fft_size != config_.fft_size) {
            fft_engine_->init(config.fft_size);
        }
        config_ = config;
        update_window_and_engine();
    } else {
        config_ = config;
    }
}

void DspPipeline::set_fft_engine(std::shared_ptr<IFftEngine> engine) {
    if (!engine) {
        throw std::invalid_argument("DspPipeline::set_fft_engine requires a non-null IFftEngine.");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    engine->init(config_.fft_size);
    fft_engine_ = std::move(engine);
    framer_.reset();
    has_orphan_byte_ = false;
    orphan_byte_ = 0;
    ema_history_.clear();
    first_frame_ = true;
}

std::string DspPipeline::active_fft_engine_name() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return fft_engine_ ? fft_engine_->name() : std::string("None");
}

void DspPipeline::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    framer_.reset();
    has_orphan_byte_ = false;
    orphan_byte_ = 0;
    ema_history_.clear();
    first_frame_ = true;
}

void DspPipeline::set_telemetry_registry(std::shared_ptr<sdr::telemetry::TelemetryRegistry> registry) {
    std::lock_guard<std::mutex> lock(mutex_);
    telemetry_registry_ = std::move(registry);
}

size_t DspPipeline::normalize_input_block(const sdr::core::SampleBlock& block) {
    if (block.sample_format == sdr::core::SampleFormat::Int16Interleaved) {
        has_orphan_byte_ = false;
        const size_t num_samples = block.size / (2 * sizeof(int16_t));
        if (normalized_scratch_.size() < num_samples) {
            normalized_scratch_.resize(num_samples);
        }
        if (num_samples > 0) {
            normalize_iq_int16(reinterpret_cast<const int16_t*>(block.data.data()),
                               normalized_scratch_.data(), num_samples);
        }
        return num_samples;
    }

    if (block.sample_format == sdr::core::SampleFormat::Float32Interleaved) {
        has_orphan_byte_ = false;
        const size_t num_samples = block.size / (2 * sizeof(float));
        if (normalized_scratch_.size() < num_samples) {
            normalized_scratch_.resize(num_samples);
        }
        if (num_samples > 0) {
            normalize_iq_float32(reinterpret_cast<const float*>(block.data.data()),
                                 normalized_scratch_.data(), num_samples);
        }
        return num_samples;
    }

    // 8-bit unsigned stream with odd-byte boundary guard to preserve I/Q pairing.
    if (!has_orphan_byte_) {
        const size_t num_samples = block.size / 2;
        if (normalized_scratch_.size() < num_samples) {
            normalized_scratch_.resize(num_samples);
        }
        if (num_samples > 0) {
            normalize_iq(block.data.data(), normalized_scratch_.data(), num_samples);
        }
        if (block.size % 2 != 0) {
            orphan_byte_ = block.data[block.size - 1];
            has_orphan_byte_ = true;
        }
        return num_samples;
    }

    // Reconstruct first complex sample from previous block's orphan I-byte and current block's first Q-byte.
    constexpr float inv_scale = 1.0f / 127.5f;
    const size_t total_bytes = 1 + block.size;
    const size_t num_samples = total_bytes / 2;
    if (normalized_scratch_.size() < num_samples) {
        normalized_scratch_.resize(num_samples);
    }

    const float i_0 = (static_cast<float>(orphan_byte_) - 127.5f) * inv_scale;
    const float q_0 = (static_cast<float>(block.data[0]) - 127.5f) * inv_scale;
    normalized_scratch_[0] = std::complex<float>(i_0, q_0);

    const size_t rem_samples = (block.size - 1) / 2;
    if (rem_samples > 0) {
        normalize_iq(block.data.data() + 1, normalized_scratch_.data() + 1, rem_samples);
    }

    has_orphan_byte_ = (total_bytes % 2 != 0);
    if (has_orphan_byte_) {
        orphan_byte_ = block.data[block.size - 1];
    }
    return num_samples;
}

void DspPipeline::compute_single_fft_frame(const std::complex<float>* frame_samples,
                                           std::chrono::steady_clock::time_point timestamp,
                                           sdr::telemetry::StageTimer& stage_timer,
                                           StageTimings& timings) {
    stage_timer.restart();
    apply_window(frame_samples, window_weights_.data(), windowed_scratch_.data(), config_.fft_size);
    timings.windowing_us += stage_timer.elapsed_us();

    stage_timer.restart();
    fft_engine_->execute(windowed_scratch_.data(), fft_out_scratch_.data());
    timings.fft_us += stage_timer.elapsed_us();

    stage_timer.restart();
    PsdCalculator::compute_psd(fft_out_scratch_.data(), config_.fft_size,
                               config_.sample_rate, window_s2_, psd_linear_scratch_);
    PsdCalculator::fftshift(psd_linear_scratch_);
    PsdCalculator::apply_ema(psd_linear_scratch_, ema_history_, config_.ema_alpha, first_frame_);
    first_frame_ = false;

    out_frame_scratch_.fft_size = config_.fft_size;
    out_frame_scratch_.sample_rate = config_.sample_rate;
    out_frame_scratch_.center_freq = config_.center_freq;
    out_frame_scratch_.timestamp = timestamp;
    out_frame_scratch_.frame_index = frame_index_++;
    PsdCalculator::to_dbfs_hz(ema_history_, out_frame_scratch_.power_dbfs_hz);
    timings.psd_ema_us += stage_timer.elapsed_us();
}

void DspPipeline::process_block(const sdr::core::SampleBlockPtr& block,
                               const std::function<void(const PsdFrame&)>& frame_callback) {
    if (!block || block->size == 0 || !frame_callback) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if (block->is_discontinuity) {
        framer_.reset();
        has_orphan_byte_ = false;
        orphan_byte_ = 0;
        first_frame_ = true;
    }

    sdr::telemetry::StageTimer total_timer;
    sdr::telemetry::StageTimer stage_timer;
    StageTimings timings{};

    const size_t num_samples = normalize_input_block(*block);
    timings.normalization_us = stage_timer.elapsed_us();

    stage_timer.restart();
    framer_.process_frames(normalized_scratch_.data(), num_samples, [&](const std::complex<float>* frame_samples) {
        timings.framer_us += stage_timer.elapsed_us();

        compute_single_fft_frame(frame_samples, block->timestamp, stage_timer, timings);
        frame_callback(out_frame_scratch_);

        stage_timer.restart();
    });
    timings.framer_us += stage_timer.elapsed_us();
    timings.total_us = total_timer.elapsed_us();

    if (telemetry_registry_) {
        telemetry_registry_->update_granular_dsp_timings(
            timings.total_us,
            timings.fft_us,
            timings.normalization_us,
            timings.framer_us,
            timings.windowing_us,
            timings.psd_ema_us
        );
    }
}

} // namespace sdr::dsp
