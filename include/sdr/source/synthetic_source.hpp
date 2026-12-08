#pragma once

#include "sdr/source/data_source.hpp"
#include "sdr/core/buffer_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <random>
#include <thread>

namespace sdr::source {

enum class SyntheticSignalType {
    SingleTone,
    DualTone,
    GaussianNoise
};

/// Hardware-free complex I/Q signal generator with phase continuity across blocks.
class SyntheticSource : public IDataSource {
public:
    explicit SyntheticSource(std::shared_ptr<sdr::core::BufferPool> pool = nullptr,
                             const SourceConfig& config = SourceConfig{});
    ~SyntheticSource() override;

    SyntheticSource(const SyntheticSource&) = delete;
    SyntheticSource& operator=(const SyntheticSource&) = delete;
    SyntheticSource(SyntheticSource&&) = delete;
    SyntheticSource& operator=(SyntheticSource&&) = delete;

    bool start(std::function<void(sdr::core::SampleBlockPtr)> callback) override;
    void stop() override;
    [[nodiscard]] bool is_running() const noexcept override;
    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] SourceConfig config() const noexcept override;
    bool configure(const SourceConfig& config) override;

    bool pause() override;
    bool resume() override;
    [[nodiscard]] bool is_paused() const noexcept override;

    void set_signal_type(SyntheticSignalType type) noexcept;
    void set_tone_frequency(double freq_hz) noexcept;
    void set_dual_tone_frequencies(double f1_hz, double f2_hz) noexcept;

private:
    void worker_loop(std::stop_token st, std::function<void(sdr::core::SampleBlockPtr)> callback);
    void generate_block_data(uint8_t* buffer, size_t sample_count, double sample_rate);

    mutable std::mutex lifecycle_mutex_;
    mutable std::mutex mutex_;
    mutable std::mutex pace_mutex_;
    mutable std::mutex pause_mutex_;
    std::condition_variable_any cv_pace_;
    std::condition_variable_any cv_pause_;

    SourceConfig config_;
    std::shared_ptr<sdr::core::BufferPool> pool_;
    std::atomic<bool> is_running_{false};
    std::atomic<bool> is_paused_{false};
    bool had_discontinuity_{false};

    SyntheticSignalType signal_type_{SyntheticSignalType::SingleTone};
    double tone_freq1_{250'000.0};
    double tone_freq2_{-500'000.0};

    double phase1_rad_{0.0};
    double phase2_rad_{0.0};

    std::mt19937_64 rng_{42};
    std::normal_distribution<float> normal_dist_{0.0f, 0.3f};

    std::jthread worker_thread_;
    uint64_t sequence_number_{0};
};

} // namespace sdr::source
