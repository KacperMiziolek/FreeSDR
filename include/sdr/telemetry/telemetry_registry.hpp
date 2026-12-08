#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sdr::telemetry {

static_assert(std::atomic<uint64_t>::is_always_lock_free, "uint64_t atomic must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "uint32_t atomic must be lock-free");
static_assert(std::atomic<float>::is_always_lock_free, "float atomic must be lock-free");

/// Cache-line-partitioned atomic counters preventing false sharing between threads.
/// Each thread domain (acquisition, DSP, recorder, GUI) occupies a dedicated 64-byte line.
struct alignas(64) TelemetryData {
    // Cache line 0: acquisition thread
    alignas(64) std::atomic<uint64_t> samples_acquired{0};
    std::atomic<uint64_t> blocks_dropped_dsp{0};
    std::atomic<uint64_t> blocks_dropped_record{0};
    std::atomic<uint32_t> dsp_queue_fill{0};
    std::atomic<uint32_t> record_queue_fill{0};
    std::atomic<float> input_throughput_sps{0.0f};

    // Cache line 1: DSP worker thread
    alignas(64) std::atomic<uint32_t> dsp_frame_time_us{0};
    std::atomic<uint32_t> dsp_fft_time_us{0};
    std::atomic<uint32_t> dsp_normalization_us{0};
    std::atomic<uint32_t> dsp_framer_us{0};
    std::atomic<uint32_t> dsp_windowing_us{0};
    std::atomic<uint32_t> dsp_psd_ema_us{0};

    // Cache line 2: recorder thread
    alignas(64) std::atomic<uint64_t> io_errors_record{0};

    // Cache line 3: GUI render thread
    alignas(64) std::atomic<uint64_t> frames_skipped_gui{0};
    std::atomic<float> rendering_fps{0.0f};
};

static_assert(sizeof(TelemetryData) == 256, "TelemetryData must be exactly 256 bytes (4 cache lines)");
static_assert(alignof(TelemetryData) == 64, "TelemetryData must be 64-byte cache-line aligned");
static_assert(offsetof(TelemetryData, samples_acquired) == 0, "Line 0 offset mismatch");
static_assert(offsetof(TelemetryData, dsp_frame_time_us) == 64, "Line 1 offset mismatch");
static_assert(offsetof(TelemetryData, io_errors_record) == 128, "Line 2 offset mismatch");
static_assert(offsetof(TelemetryData, frames_skipped_gui) == 192, "Line 3 offset mismatch");

/// Lock-free telemetry registry shared across acquisition, DSP, recorder, and GUI threads.
class TelemetryRegistry {
public:
    TelemetryRegistry() = default;
    ~TelemetryRegistry() = default;

    TelemetryRegistry(const TelemetryRegistry&) = delete;
    TelemetryRegistry& operator=(const TelemetryRegistry&) = delete;
    TelemetryRegistry(TelemetryRegistry&&) = delete;
    TelemetryRegistry& operator=(TelemetryRegistry&&) = delete;

    [[nodiscard]] TelemetryData& data() noexcept { return data_; }
    [[nodiscard]] const TelemetryData& data() const noexcept { return data_; }

    void record_samples_acquired(uint64_t count) noexcept {
        data_.samples_acquired.fetch_add(count, std::memory_order_relaxed);
    }

    void record_block_dropped_dsp() noexcept {
        data_.blocks_dropped_dsp.fetch_add(1, std::memory_order_relaxed);
    }

    void record_block_dropped_record() noexcept {
        data_.blocks_dropped_record.fetch_add(1, std::memory_order_relaxed);
    }

    void record_frame_skipped_gui() noexcept {
        data_.frames_skipped_gui.fetch_add(1, std::memory_order_relaxed);
    }

    void record_io_error() noexcept {
        data_.io_errors_record.fetch_add(1, std::memory_order_relaxed);
    }

    void update_granular_dsp_timings(uint32_t total_us, uint32_t fft_us,
                                     uint32_t norm_us, uint32_t framer_us,
                                     uint32_t win_us, uint32_t ema_us) noexcept {
        data_.dsp_frame_time_us.store(total_us, std::memory_order_relaxed);
        data_.dsp_fft_time_us.store(fft_us, std::memory_order_relaxed);
        data_.dsp_normalization_us.store(norm_us, std::memory_order_relaxed);
        data_.dsp_framer_us.store(framer_us, std::memory_order_relaxed);
        data_.dsp_windowing_us.store(win_us, std::memory_order_relaxed);
        data_.dsp_psd_ema_us.store(ema_us, std::memory_order_relaxed);
    }

    void update_rendering_fps(float fps) noexcept {
        data_.rendering_fps.store(fps, std::memory_order_relaxed);
    }

    void update_throughput(float sps) noexcept {
        data_.input_throughput_sps.store(sps, std::memory_order_relaxed);
    }

    void update_queue_fill(uint32_t dsp_fill, uint32_t record_fill) noexcept {
        data_.dsp_queue_fill.store(dsp_fill, std::memory_order_relaxed);
        data_.record_queue_fill.store(record_fill, std::memory_order_relaxed);
    }

    void reset() noexcept {
        data_.samples_acquired.store(0, std::memory_order_relaxed);
        data_.blocks_dropped_dsp.store(0, std::memory_order_relaxed);
        data_.blocks_dropped_record.store(0, std::memory_order_relaxed);
        data_.dsp_queue_fill.store(0, std::memory_order_relaxed);
        data_.record_queue_fill.store(0, std::memory_order_relaxed);
        data_.input_throughput_sps.store(0.0f, std::memory_order_relaxed);

        data_.dsp_frame_time_us.store(0, std::memory_order_relaxed);
        data_.dsp_fft_time_us.store(0, std::memory_order_relaxed);
        data_.dsp_normalization_us.store(0, std::memory_order_relaxed);
        data_.dsp_framer_us.store(0, std::memory_order_relaxed);
        data_.dsp_windowing_us.store(0, std::memory_order_relaxed);
        data_.dsp_psd_ema_us.store(0, std::memory_order_relaxed);

        data_.io_errors_record.store(0, std::memory_order_relaxed);

        data_.frames_skipped_gui.store(0, std::memory_order_relaxed);
        data_.rendering_fps.store(0.0f, std::memory_order_relaxed);
    }

private:
    TelemetryData data_;
};

} // namespace sdr::telemetry

