#include "sdr/source/synthetic_source.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace sdr::source {

namespace {
constexpr double TWO_PI = 2.0 * std::numbers::pi_v<double>;

inline uint8_t quantize_sample(float s) noexcept {
    if (std::isnan(s)) return 128;
    if (s >= 1.0f) return 255;
    if (s <= -1.0f) return 0;
    const long rounded = std::lround(127.5f + 127.5f * s);
    return static_cast<uint8_t>(std::clamp(rounded, 0L, 255L));
}

inline double wrap_2pi(double theta) noexcept {
    return theta - TWO_PI * std::floor(theta / TWO_PI);
}

inline void advance_phase(double& phase, double step) noexcept {
    phase += step;
    if (phase >= TWO_PI) {
        phase -= TWO_PI;
    } else if (phase < 0.0) {
        phase += TWO_PI;
    }
}

void stop_and_join_thread(std::jthread& t) {
    if (!t.joinable()) {
        return;
    }
    t.request_stop();
    if (t.get_id() == std::this_thread::get_id()) {
        t.detach();
    } else {
        t.join();
    }
}
} // namespace

SyntheticSource::SyntheticSource(std::shared_ptr<sdr::core::BufferPool> pool,
                                 const SourceConfig& config)
    : config_(config), pool_(std::move(pool)) {
    if (config_.sample_rate <= 0.0) {
        throw std::invalid_argument("SyntheticSource: sample_rate must be positive");
    }
    if (!pool_) {
        pool_ = std::make_shared<sdr::core::BufferPool>(32, sdr::core::SampleBlock::CAPACITY);
    }
}

SyntheticSource::~SyntheticSource() {
    stop();
}

bool SyntheticSource::start(std::function<void(sdr::core::SampleBlockPtr)> callback) {
    if (!callback) {
        return false;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);

    std::jthread old_thread;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (is_running_.load(std::memory_order_relaxed)) {
            return false;
        }
        if (worker_thread_.joinable()) {
            old_thread = std::move(worker_thread_);
        }
    }

    stop_and_join_thread(old_thread);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        rng_.seed(42);
        phase1_rad_ = 0.0;
        phase2_rad_ = 0.0;
        sequence_number_ = 0;
        had_discontinuity_ = false;

        is_paused_.store(false, std::memory_order_release);
        is_running_.store(true, std::memory_order_release);
        worker_thread_ = std::jthread([this, cb = std::move(callback)](std::stop_token st) {
            worker_loop(st, cb);
        });
    }

    return true;
}

void SyntheticSource::stop() {
    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);

    if (is_running_.exchange(false, std::memory_order_acq_rel)) {
        is_paused_.store(false, std::memory_order_release);
        cv_pause_.notify_all();
        cv_pace_.notify_all();
    }

    std::jthread thread_to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (worker_thread_.joinable()) {
            thread_to_join = std::move(worker_thread_);
        }
    }
    stop_and_join_thread(thread_to_join);
}

bool SyntheticSource::is_running() const noexcept {
    return is_running_.load(std::memory_order_acquire);
}

std::string SyntheticSource::name() const noexcept {
    return "Synthetic Signal Generator";
}

SourceConfig SyntheticSource::config() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

bool SyntheticSource::configure(const SourceConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config.sample_rate <= 0.0) {
        return false;
    }
    config_ = config;
    return true;
}

bool SyntheticSource::pause() {
    if (!is_running_.load(std::memory_order_acquire)) {
        return false;
    }
    is_paused_.store(true, std::memory_order_release);
    cv_pace_.notify_all();
    return true;
}

bool SyntheticSource::resume() {
    if (!is_running_.load(std::memory_order_acquire)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(pause_mutex_);
        is_paused_.store(false, std::memory_order_release);
    }
    cv_pause_.notify_all();
    return true;
}

bool SyntheticSource::is_paused() const noexcept {
    return is_paused_.load(std::memory_order_acquire);
}

void SyntheticSource::set_signal_type(SyntheticSignalType type) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    signal_type_ = type;
}

void SyntheticSource::set_tone_frequency(double freq_hz) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    tone_freq1_ = freq_hz;
}

void SyntheticSource::set_dual_tone_frequencies(double f1_hz, double f2_hz) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    tone_freq1_ = f1_hz;
    tone_freq2_ = f2_hz;
}

void SyntheticSource::generate_block_data(uint8_t* buffer, size_t sample_count, double sample_rate) {
    constexpr float kAmp1 = 0.5f;
    constexpr float kAmp2 = 0.3f;
    const double dt = 1.0 / sample_rate;
    const double dphi1 = TWO_PI * tone_freq1_ * dt;
    const double dphi2 = TWO_PI * tone_freq2_ * dt;

    switch (signal_type_) {
    case SyntheticSignalType::SingleTone: {
        for (size_t n = 0; n < sample_count; ++n) {
            const float i_val = kAmp1 * static_cast<float>(std::cos(phase1_rad_));
            const float q_val = kAmp1 * static_cast<float>(std::sin(phase1_rad_));
            buffer[2 * n]     = quantize_sample(i_val);
            buffer[2 * n + 1] = quantize_sample(q_val);
            advance_phase(phase1_rad_, dphi1);
        }
        phase1_rad_ = wrap_2pi(phase1_rad_);
        break;
    }
    case SyntheticSignalType::DualTone: {
        for (size_t n = 0; n < sample_count; ++n) {
            const float i_val = kAmp1 * static_cast<float>(std::cos(phase1_rad_)) +
                                kAmp2 * static_cast<float>(std::cos(phase2_rad_));
            const float q_val = kAmp1 * static_cast<float>(std::sin(phase1_rad_)) +
                                kAmp2 * static_cast<float>(std::sin(phase2_rad_));
            buffer[2 * n]     = quantize_sample(i_val);
            buffer[2 * n + 1] = quantize_sample(q_val);
            advance_phase(phase1_rad_, dphi1);
            advance_phase(phase2_rad_, dphi2);
        }
        phase1_rad_ = wrap_2pi(phase1_rad_);
        phase2_rad_ = wrap_2pi(phase2_rad_);
        break;
    }
    case SyntheticSignalType::GaussianNoise: {
        for (size_t n = 0; n < sample_count; ++n) {
            float i_val = kAmp1 * normal_dist_(rng_);
            float q_val = kAmp1 * normal_dist_(rng_);
            buffer[2 * n]     = quantize_sample(i_val);
            buffer[2 * n + 1] = quantize_sample(q_val);
        }
        break;
    }
    }
}

void SyntheticSource::worker_loop(std::stop_token st, std::function<void(sdr::core::SampleBlockPtr)> callback) {
    constexpr size_t BLOCK_BYTES = 65536;
    constexpr size_t SAMPLES_PER_BLOCK = BLOCK_BYTES / 2;

    auto next_block_time = std::chrono::steady_clock::now();

    while (!st.stop_requested() && is_running_.load(std::memory_order_relaxed)) {
        while (is_paused_.load(std::memory_order_acquire) && !st.stop_requested()) {
            std::unique_lock<std::mutex> lock(pause_mutex_);
            cv_pause_.wait(lock, st, [this, &st] {
                return !is_paused_.load(std::memory_order_relaxed) || st.stop_requested();
            });
            next_block_time = std::chrono::steady_clock::now(); // Re-anchor pacing timeline after resume.
        }
        if (st.stop_requested() || !is_running_.load(std::memory_order_relaxed)) {
            break;
        }

        double current_sample_rate = 2'400'000.0;
        std::shared_ptr<sdr::core::BufferPool> local_pool;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            current_sample_rate = config_.sample_rate;
            local_pool = pool_;
        }

        const double block_duration_sec = static_cast<double>(SAMPLES_PER_BLOCK) / current_sample_rate;
        const auto block_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(block_duration_sec));

        auto block = local_pool ? local_pool->acquire() : nullptr;
        if (!block) {
            had_discontinuity_ = true;
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        block->size = BLOCK_BYTES;
        block->sequence_number = sequence_number_++;
        block->timestamp = std::chrono::steady_clock::now();
        block->is_discontinuity = had_discontinuity_;
        had_discontinuity_ = false;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            generate_block_data(block->data.data(), SAMPLES_PER_BLOCK, current_sample_rate);
        }

        callback(std::move(block));

        next_block_time += block_duration;
        auto now = std::chrono::steady_clock::now();
        if (next_block_time > now) {
            std::unique_lock<std::mutex> lock(pace_mutex_);
            cv_pace_.wait_until(lock, st, next_block_time, [this, &st] {
                return st.stop_requested() || !is_running_.load(std::memory_order_relaxed) || is_paused_.load(std::memory_order_relaxed);
            });
        } else if (now - next_block_time > std::chrono::milliseconds(50)) {
            next_block_time = now;
        }
    }
}

} // namespace sdr::source
