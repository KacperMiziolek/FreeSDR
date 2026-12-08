#include "sdr/source/rtl_sdr_source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(ENABLE_RTLSDR) && ENABLE_RTLSDR
extern "C" {
#include <rtl-sdr.h>
}
#endif

namespace {

static void stop_and_join_thread(std::jthread& t) {
    if (!t.joinable()) {
        return;
    }
    t.request_stop();
    if (t.get_id() != std::this_thread::get_id()) {
        t.join();
    }
}

bool validate_source_config(const sdr::source::SourceConfig& cfg, std::string& error_out) {
    constexpr double MAX_U32 = static_cast<double>(std::numeric_limits<uint32_t>::max());
    constexpr double MAX_ABS_GAIN_DB = 1000.0;
    if (!std::isfinite(cfg.sample_rate) || cfg.sample_rate < 1.0 || cfg.sample_rate > MAX_U32) {
        error_out = "RTL-SDR configuration rejected: sample_rate must be finite and within [1, 4294967295] Hz";
        return false;
    }
    if (!std::isfinite(cfg.center_freq) || cfg.center_freq < 1.0 || cfg.center_freq > MAX_U32) {
        error_out = "RTL-SDR configuration rejected: center_freq must be finite and within [1, 4294967295] Hz";
        return false;
    }
    if (!std::isfinite(cfg.gain) || std::abs(cfg.gain) > MAX_ABS_GAIN_DB) {
        error_out = "RTL-SDR configuration rejected: gain must be finite and within [-1000, 1000] dB";
        return false;
    }
    return true;
}

#if defined(ENABLE_RTLSDR) && ENABLE_RTLSDR
class ScopedThreadIdGuard {
public:
    explicit ScopedThreadIdGuard(std::atomic<std::thread::id>& slot) noexcept
        : slot_(slot), prev_(slot.exchange(std::this_thread::get_id(), std::memory_order_acq_rel)) {}
    ~ScopedThreadIdGuard() {
        slot_.store(prev_, std::memory_order_release);
    }
    ScopedThreadIdGuard(const ScopedThreadIdGuard&) = delete;
    ScopedThreadIdGuard& operator=(const ScopedThreadIdGuard&) = delete;

private:
    std::atomic<std::thread::id>& slot_;
    std::thread::id prev_;
};

uint32_t quantize_u32(double value) noexcept {
    return static_cast<uint32_t>(std::llround(value));
}

struct RtlSdrAsyncContext {
    sdr::source::RtlSdrSource* self{nullptr};
    rtlsdr_dev_t* dev{nullptr};
    std::stop_token stop_token{};
};

bool apply_device_config(rtlsdr_dev_t* dev,
                         const sdr::source::SourceConfig& cfg,
                         std::string& error_out) {
    const uint32_t sr = quantize_u32(cfg.sample_rate);
    const int sr_rc = rtlsdr_set_sample_rate(dev, sr);
    if (sr_rc < 0) {
        error_out = "rtlsdr_set_sample_rate(" + std::to_string(sr) + ") failed (rc=" + std::to_string(sr_rc) + ")";
        return false;
    }

    const uint32_t fc = quantize_u32(cfg.center_freq);
    const int fc_rc = rtlsdr_set_center_freq(dev, fc);
    if (fc_rc < 0) {
        error_out = "rtlsdr_set_center_freq(" + std::to_string(fc) + ") failed (rc=" + std::to_string(fc_rc) + ")";
        return false;
    }

    const int gain_mode_rc = rtlsdr_set_tuner_gain_mode(dev, cfg.auto_gain ? 0 : 1);
    if (gain_mode_rc < 0) {
        error_out = "rtlsdr_set_tuner_gain_mode(" + std::string(cfg.auto_gain ? "auto" : "manual") +
                    ") failed (rc=" + std::to_string(gain_mode_rc) + ")";
        return false;
    }

    if (!cfg.auto_gain) {
        const int tenths_db = static_cast<int>(std::lround(cfg.gain * 10.0));
        const int gain_rc = rtlsdr_set_tuner_gain(dev, tenths_db);
        if (gain_rc < 0) {
            error_out = "rtlsdr_set_tuner_gain(" + std::to_string(tenths_db) +
                        " tenths-dB) failed (rc=" + std::to_string(gain_rc) + ")";
            return false;
        }
    }

    return true;
}
#endif

} // namespace

namespace sdr::source {

RtlSdrSource::RtlSdrSource(std::shared_ptr<sdr::core::BufferPool> pool,
                           const SourceConfig& config)
    : config_(config), pool_(std::move(pool)) {
    if (!std::isfinite(config_.sample_rate) || config_.sample_rate <= 0.0) {
        throw std::invalid_argument("RtlSdrSource: sample_rate must be positive");
    }
    if (!pool_) {
        pool_ = std::make_shared<sdr::core::BufferPool>(64, sdr::core::SampleBlock::CAPACITY);
    }
}

RtlSdrSource::~RtlSdrSource() {
    stop();
}

bool RtlSdrSource::is_running() const noexcept {
    return is_running_.load(std::memory_order_acquire);
}

SourceConfig RtlSdrSource::config() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

std::string RtlSdrSource::last_error() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return last_error_;
}

void RtlSdrSource::set_error_callback(ErrorCallback cb) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    error_callback_ = std::move(cb);
}

void RtlSdrSource::set_error(std::string message) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_ = std::move(message);
}

void RtlSdrSource::clear_error() {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_.clear();
}

bool RtlSdrSource::is_called_from_async_thread() const noexcept {
    return std::this_thread::get_id() == async_thread_id_.load(std::memory_order_acquire);
}

#if defined(ENABLE_RTLSDR) && ENABLE_RTLSDR

void RtlSdrSource::handle_async_samples(const uint8_t* data, size_t len) {
    if (!data || len == 0 || !is_running_.load(std::memory_order_acquire) ||
        stop_requested_.load(std::memory_order_acquire)) {
        return;
    }

    std::shared_ptr<sdr::core::BufferPool> local_pool;
    std::function<void(sdr::core::SampleBlockPtr)> local_callback;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        local_pool = pool_;
        local_callback = sample_callback_;
    }

    if (!local_pool || !local_callback) {
        return;
    }

    size_t offset = 0;
    while (offset < len) {
        if (!is_running_.load(std::memory_order_acquire) ||
            stop_requested_.load(std::memory_order_acquire)) {
            break;
        }

        auto block = local_pool->acquire();
        if (!block) {
            had_discontinuity_.store(true, std::memory_order_relaxed);
            break;
        }

        const size_t raw_cap = block->data.size();
        const size_t max_chunk = (raw_cap >= 2) ? (raw_cap - (raw_cap % 2)) : raw_cap;
        if (max_chunk == 0) {
            had_discontinuity_.store(true, std::memory_order_relaxed);
            break;
        }

        const size_t chunk_bytes = std::min(len - offset, max_chunk);
        std::memcpy(block->data.data(), data + offset, chunk_bytes);
        block->size = chunk_bytes;
        block->sample_format = sdr::core::SampleFormat::Uint8Interleaved;
        block->sequence_number = sequence_number_.fetch_add(1, std::memory_order_relaxed);
        block->timestamp = std::chrono::steady_clock::now();
        block->is_discontinuity = had_discontinuity_.exchange(false, std::memory_order_relaxed);

        local_callback(std::move(block));
        offset += chunk_bytes;
    }
}

void RtlSdrSource::handle_async_exit(int async_rc) {
    is_running_.store(false, std::memory_order_release);
    if (async_rc == 0 || stop_requested_.load(std::memory_order_acquire)) {
        return;
    }

    const std::string msg =
        "RTL-SDR async streaming failed (librtlsdr rc=" + std::to_string(async_rc) +
        "; possible USB disconnect or transfer error)";
    ErrorCallback cb;
    {
        std::lock_guard<std::mutex> err_lock(error_mutex_);
        last_error_ = msg;
        cb = error_callback_;
    }
    if (cb) {
        cb(msg);
    }
}

bool RtlSdrSource::is_hardware_supported() noexcept {
    return true;
}

uint32_t RtlSdrSource::device_count() noexcept {
    return rtlsdr_get_device_count();
}

std::string RtlSdrSource::name() const noexcept {
    return "RTL-SDR Hardware Tuner";
}

void RtlSdrSource::async_callback(unsigned char* buf, uint32_t len, void* raw_ctx) {
    auto* ctx = static_cast<RtlSdrAsyncContext*>(raw_ctx);
    if (!ctx || !ctx->self) {
        return;
    }
    if (ctx->stop_token.stop_requested() ||
        ctx->self->stop_requested_.load(std::memory_order_acquire) ||
        !ctx->self->is_running_.load(std::memory_order_acquire)) {
        if (ctx->dev) {
            rtlsdr_cancel_async(ctx->dev);
        }
        return;
    }
    if (!buf || len == 0) {
        return;
    }
    ctx->self->handle_async_samples(static_cast<const uint8_t*>(buf), static_cast<size_t>(len));
}

void RtlSdrSource::async_worker_loop(std::stop_token st, void* raw_dev) {
    ScopedThreadIdGuard worker_guard(async_thread_id_);
    auto* dev = static_cast<rtlsdr_dev_t*>(raw_dev);
    RtlSdrAsyncContext ctx{this, dev, st};
    std::stop_callback stop_cb(st, [dev]() noexcept {
        if (dev) {
            rtlsdr_cancel_async(dev);
        }
    });

    if (st.stop_requested() ||
        stop_requested_.load(std::memory_order_acquire) ||
        !is_running_.load(std::memory_order_acquire)) {
        handle_async_exit(0);
        return;
    }

    const int rc = rtlsdr_read_async(dev, &RtlSdrSource::async_callback, &ctx, 16, 65536);
    handle_async_exit(rc);
}

bool RtlSdrSource::start(std::function<void(sdr::core::SampleBlockPtr)> callback) {
    if (is_called_from_async_thread()) {
        set_error("RTL-SDR start failed: cannot start synchronously from async worker thread");
        return false;
    }
    if (!callback) {
        set_error("RTL-SDR start failed: null sample callback");
        return false;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    if (is_running_.load(std::memory_order_acquire)) {
        set_error("RTL-SDR source is already running");
        return false;
    }

    // Reclaim any leftover worker thread or handle from an unexpected async disconnect
    std::jthread stale_thread;
    void* stale_dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (async_thread_.joinable()) {
            stale_thread = std::move(async_thread_);
        }
        stale_dev = dev_handle_;
        dev_handle_ = nullptr;
    }
    stop_and_join_thread(stale_thread);
    if (stale_dev) {
        rtlsdr_close(static_cast<rtlsdr_dev_t*>(stale_dev));
    }

    SourceConfig local_cfg;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        local_cfg = config_;
    }

    std::string err;
    if (!validate_source_config(local_cfg, err)) {
        set_error(err);
        return false;
    }

    if (rtlsdr_get_device_count() == 0) {
        set_error("No RTL-SDR hardware device detected (device_count == 0)");
        return false;
    }

    rtlsdr_dev_t* dev = nullptr;
    const int open_rc = rtlsdr_open(&dev, 0);
    if (open_rc < 0 || !dev) {
        set_error("rtlsdr_open(0) failed (rc=" + std::to_string(open_rc) + ")");
        return false;
    }

    if (!apply_device_config(dev, local_cfg, err)) {
        rtlsdr_close(dev);
        set_error(err);
        return false;
    }

    const int reset_rc = rtlsdr_reset_buffer(dev);
    if (reset_rc < 0) {
        rtlsdr_close(dev);
        set_error("rtlsdr_reset_buffer() failed (rc=" + std::to_string(reset_rc) + ")");
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        dev_handle_ = dev;
        sample_callback_ = std::move(callback);
        sequence_number_.store(0, std::memory_order_relaxed);
        had_discontinuity_.store(false, std::memory_order_relaxed);
        stop_requested_.store(false, std::memory_order_release);
        clear_error();
        is_running_.store(true, std::memory_order_release);
        async_thread_ = std::jthread([this, dev](std::stop_token st) {
            async_worker_loop(st, dev);
        });
    }

    return true;
}

void RtlSdrSource::stop() {
    if (is_called_from_async_thread()) {
        stop_requested_.store(true, std::memory_order_release);
        is_running_.store(false, std::memory_order_release);
        rtlsdr_dev_t* dev = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            dev = static_cast<rtlsdr_dev_t*>(dev_handle_);
        }
        if (dev) {
            rtlsdr_cancel_async(dev);
        }
        return;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    stop_requested_.store(true, std::memory_order_release);
    is_running_.store(false, std::memory_order_release);

    std::jthread thread_to_join;
    rtlsdr_dev_t* dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (async_thread_.joinable()) {
            thread_to_join = std::move(async_thread_);
        }
        dev = static_cast<rtlsdr_dev_t*>(dev_handle_);
    }

    if (thread_to_join.joinable()) {
        thread_to_join.request_stop();
    }
    if (dev) {
        rtlsdr_cancel_async(dev);
    }
    stop_and_join_thread(thread_to_join);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (dev_handle_) {
            rtlsdr_close(static_cast<rtlsdr_dev_t*>(dev_handle_));
            dev_handle_ = nullptr;
        }
        sample_callback_ = nullptr;
    }
}

bool RtlSdrSource::configure(const SourceConfig& config) {
    if (is_called_from_async_thread()) {
        set_error("RTL-SDR configure failed: cannot reconfigure synchronously from async worker thread");
        return false;
    }

    std::string err;
    if (!validate_source_config(config, err)) {
        set_error(err);
        return false;
    }

    ErrorCallback pending_cb;
    std::string pending_err;
    {
        std::unique_lock<std::mutex> life_lock(lifecycle_mutex_);

        bool running = false;
        rtlsdr_dev_t* dev = nullptr;
        SourceConfig old_cfg{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running = is_running_.load(std::memory_order_acquire);
            dev = static_cast<rtlsdr_dev_t*>(dev_handle_);
            old_cfg = config_;
            if (!running || !dev) {
                config_ = config;
                clear_error();
                return true;
            }
        }

        // Running with an active hardware handle:
        if (quantize_u32(config.sample_rate) == quantize_u32(old_cfg.sample_rate)) {
            // Live tuning for center frequency and gain without stopping async stream
            const uint32_t old_fc = quantize_u32(old_cfg.center_freq);
            const uint32_t fc = quantize_u32(config.center_freq);
            const int fc_rc = rtlsdr_set_center_freq(dev, fc);
            if (fc_rc < 0) {
                set_error("rtlsdr_set_center_freq(" + std::to_string(fc) + ") failed (rc=" + std::to_string(fc_rc) + ")");
                return false;
            }

            const int mode_rc = rtlsdr_set_tuner_gain_mode(dev, config.auto_gain ? 0 : 1);
            if (mode_rc < 0) {
                std::string msg = "rtlsdr_set_tuner_gain_mode(" +
                                  std::string(config.auto_gain ? "auto" : "manual") +
                                  ") failed (rc=" + std::to_string(mode_rc) + ")";
                if (fc != old_fc) {
                    const int rb_fc_rc = rtlsdr_set_center_freq(dev, old_fc);
                    if (rb_fc_rc < 0) {
                        msg += " (center_freq rollback rc=" + std::to_string(rb_fc_rc) + ")";
                    }
                }
                set_error(std::move(msg));
                return false;
            }

            if (!config.auto_gain) {
                const int tenths_db = static_cast<int>(std::lround(config.gain * 10.0));
                const int gain_rc = rtlsdr_set_tuner_gain(dev, tenths_db);
                if (gain_rc < 0) {
                    std::string msg = "rtlsdr_set_tuner_gain(" + std::to_string(tenths_db) +
                                      " tenths-dB) failed (rc=" + std::to_string(gain_rc) + ")";
                    if (old_cfg.auto_gain != config.auto_gain) {
                        const int rb_mode_rc = rtlsdr_set_tuner_gain_mode(dev, old_cfg.auto_gain ? 0 : 1);
                        if (rb_mode_rc < 0) {
                            msg += " (gain_mode rollback rc=" + std::to_string(rb_mode_rc) + ")";
                        }
                    }
                    if (!old_cfg.auto_gain) {
                        const int old_tenths_db = static_cast<int>(std::lround(old_cfg.gain * 10.0));
                        const int rb_gain_rc = rtlsdr_set_tuner_gain(dev, old_tenths_db);
                        if (rb_gain_rc < 0) {
                            msg += " (gain rollback rc=" + std::to_string(rb_gain_rc) + ")";
                        }
                    }
                    if (fc != old_fc) {
                        const int rb_fc_rc = rtlsdr_set_center_freq(dev, old_fc);
                        if (rb_fc_rc < 0) {
                            msg += " (center_freq rollback rc=" + std::to_string(rb_fc_rc) + ")";
                        }
                    }
                    set_error(std::move(msg));
                    return false;
                }
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                config_ = config;
            }
            clear_error();
            return true;
        }

        // Sample rate changed while streaming: controlled async stream restart with rollback
        stop_requested_.store(true, std::memory_order_release);
        is_running_.store(false, std::memory_order_release);

        std::jthread thread_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (async_thread_.joinable()) {
                thread_to_join = std::move(async_thread_);
            }
        }
        if (thread_to_join.joinable()) {
            thread_to_join.request_stop();
        }
        rtlsdr_cancel_async(dev);
        stop_and_join_thread(thread_to_join);

        bool applied = apply_device_config(dev, config, err);
        if (applied) {
            const int reset_rc = rtlsdr_reset_buffer(dev);
            if (reset_rc < 0) {
                err = "rtlsdr_reset_buffer() failed during sample-rate restart (rc=" +
                      std::to_string(reset_rc) + ")";
                applied = false;
            }
        }

        if (applied) {
            std::lock_guard<std::mutex> lock(mutex_);
            config_ = config;
            stop_requested_.store(false, std::memory_order_release);
            had_discontinuity_.store(true, std::memory_order_relaxed);
            clear_error();
            is_running_.store(true, std::memory_order_release);
            async_thread_ = std::jthread([this, dev](std::stop_token st) {
                async_worker_loop(st, dev);
            });
            return true;
        }

        // Attempt rollback to previous configuration
        std::string rollback_err;
        if (apply_device_config(dev, old_cfg, rollback_err) && rtlsdr_reset_buffer(dev) >= 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_requested_.store(false, std::memory_order_release);
            had_discontinuity_.store(true, std::memory_order_relaxed);
            set_error(err);
            is_running_.store(true, std::memory_order_release);
            async_thread_ = std::jthread([this, dev](std::stop_token st) {
                async_worker_loop(st, dev);
            });
            return false;
        }

        // Rollback failed (e.g. device disconnected): close device cleanly
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (dev_handle_) {
                rtlsdr_close(static_cast<rtlsdr_dev_t*>(dev_handle_));
                dev_handle_ = nullptr;
            }
            sample_callback_ = nullptr;
        }
        is_running_.store(false, std::memory_order_release);
        pending_err = err + " (rollback also failed: " + rollback_err + ")";
        {
            std::lock_guard<std::mutex> err_lock(error_mutex_);
            last_error_ = pending_err;
            pending_cb = error_callback_;
        }
    }

    if (pending_cb && !pending_err.empty()) {
        pending_cb(pending_err);
    }
    return false;
}

#else
// Headless / stub fallback when -DENABLE_RTLSDR=OFF (or driver absent)

bool RtlSdrSource::is_hardware_supported() noexcept {
    return false;
}

uint32_t RtlSdrSource::device_count() noexcept {
    return 0;
}

std::string RtlSdrSource::name() const noexcept {
    return "RTL-SDR (Hardware Disabled / Stub)";
}

bool RtlSdrSource::start(std::function<void(sdr::core::SampleBlockPtr)> callback) {
    if (is_called_from_async_thread()) {
        set_error("RTL-SDR start failed: cannot start synchronously from async worker thread");
        return false;
    }
    if (!callback) {
        set_error("RTL-SDR start failed: null sample callback");
        return false;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    if (is_running_.load(std::memory_order_acquire)) {
        set_error("RTL-SDR source is already running");
        return false;
    }

    std::jthread stale_thread;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (async_thread_.joinable()) {
            stale_thread = std::move(async_thread_);
        }
        dev_handle_ = nullptr;
    }
    stop_and_join_thread(stale_thread);

    set_error("RTL-SDR hardware support is disabled at compile time (ENABLE_RTLSDR=OFF).");
    return false;
}

void RtlSdrSource::stop() {
    if (is_called_from_async_thread()) {
        stop_requested_.store(true, std::memory_order_release);
        is_running_.store(false, std::memory_order_release);
        return;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    stop_requested_.store(true, std::memory_order_release);
    is_running_.store(false, std::memory_order_release);

    std::jthread thread_to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (async_thread_.joinable()) {
            thread_to_join = std::move(async_thread_);
        }
        dev_handle_ = nullptr;
        sample_callback_ = nullptr;
    }
    stop_and_join_thread(thread_to_join);
}

bool RtlSdrSource::configure(const SourceConfig& config) {
    if (is_called_from_async_thread()) {
        set_error("RTL-SDR configure failed: cannot reconfigure synchronously from async worker thread");
        return false;
    }

    std::string err;
    if (!validate_source_config(config, err)) {
        set_error(err);
        return false;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }
    clear_error();
    return true;
}

#endif

} // namespace sdr::source
