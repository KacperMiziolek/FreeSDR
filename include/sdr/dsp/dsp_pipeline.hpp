#pragma once

#include "sdr/core/types.hpp"
#include "sdr/dsp/fft_engine.hpp"
#include "sdr/dsp/framer.hpp"
#include "sdr/dsp/normalizer.hpp"
#include "sdr/dsp/psd_calculator.hpp"
#include "sdr/dsp/window.hpp"
#include "sdr/telemetry/telemetry_registry.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sdr::telemetry {
class StageTimer;
}

namespace sdr::dsp {

/// Frequency-domain PSD frame in centered [-Fs/2, +Fs/2) order.
struct PsdFrame {
    size_t fft_size{4096};
    double sample_rate{2'400'000.0};
    double center_freq{100'000'000.0};
    std::vector<float> power_dbfs_hz;
    std::chrono::steady_clock::time_point timestamp{};
    uint64_t frame_index{0};
};

struct DspConfig {
    size_t fft_size{4096};
    double sample_rate{2'400'000.0};
    double center_freq{100'000'000.0};
    WindowType window_type{WindowType::Hann};
    float ema_alpha{0.2f};
};

/// Thread-safe DSP pipeline converting raw I/Q SampleBlocks into calibrated PSD frames.
///
/// Preserves 2-byte I/Q pairing across odd-sized uint8 blocks via orphan_byte_,
/// frames samples without overlap, applies windowing, FFT, PSD normalization,
/// fftshift, linear EMA, and dBFS/Hz scaling using pre-allocated scratch buffers.
class DspPipeline {
public:
    explicit DspPipeline(std::shared_ptr<IFftEngine> fft_engine = nullptr,
                         const DspConfig& config = DspConfig{});
    ~DspPipeline() = default;

    DspPipeline(const DspPipeline&) = delete;
    DspPipeline& operator=(const DspPipeline&) = delete;
    DspPipeline(DspPipeline&&) = delete;
    DspPipeline& operator=(DspPipeline&&) = delete;

    void configure(const DspConfig& config);

    /// Initializes engine to config_.fft_size before swapping and resetting state
    /// (strong exception safety if init() throws).
    void set_fft_engine(std::shared_ptr<IFftEngine> engine);

    [[nodiscard]] std::string active_fft_engine_name() const;
    void reset();
    void set_telemetry_registry(std::shared_ptr<sdr::telemetry::TelemetryRegistry> registry);

    void process_block(const sdr::core::SampleBlockPtr& block,
                       const std::function<void(const PsdFrame&)>& frame_callback);

private:
    struct StageTimings {
        uint32_t normalization_us{0};
        uint32_t framer_us{0};
        uint32_t windowing_us{0};
        uint32_t fft_us{0};
        uint32_t psd_ema_us{0};
        uint32_t total_us{0};
    };

    void update_window_and_engine();
    size_t normalize_input_block(const sdr::core::SampleBlock& block);
    void compute_single_fft_frame(const std::complex<float>* frame_samples,
                                  std::chrono::steady_clock::time_point timestamp,
                                  sdr::telemetry::StageTimer& stage_timer,
                                  StageTimings& timings);

    mutable std::mutex mutex_;
    DspConfig config_;
    std::shared_ptr<IFftEngine> fft_engine_;

    Framer framer_;
    std::vector<float> window_weights_;
    float window_s2_{1.0f};

    bool has_orphan_byte_{false};
    uint8_t orphan_byte_{0};

    std::vector<std::complex<float>> normalized_scratch_;
    std::vector<std::complex<float>> windowed_scratch_;
    std::vector<std::complex<float>> fft_out_scratch_;
    std::vector<float> psd_linear_scratch_;
    std::vector<float> ema_history_;
    PsdFrame out_frame_scratch_;

    uint64_t frame_index_{0};
    bool first_frame_{true};

    std::shared_ptr<sdr::telemetry::TelemetryRegistry> telemetry_registry_;
};

} // namespace sdr::dsp
