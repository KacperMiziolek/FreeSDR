#pragma once

#include "sdr/source/data_source.hpp"
#include "sdr/core/buffer_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>

namespace sdr::source {

/// RTL-SDR hardware source using asynchronous librtlsdr streaming,
/// or a compile-time stub when ENABLE_RTLSDR is disabled.
class RtlSdrSource : public IDataSource {
public:
    explicit RtlSdrSource(std::shared_ptr<sdr::core::BufferPool> pool = nullptr,
                          const SourceConfig& config = SourceConfig{});
    ~RtlSdrSource() override;

    RtlSdrSource(const RtlSdrSource&) = delete;
    RtlSdrSource& operator=(const RtlSdrSource&) = delete;
    RtlSdrSource(RtlSdrSource&&) = delete;
    RtlSdrSource& operator=(RtlSdrSource&&) = delete;

    bool start(std::function<void(sdr::core::SampleBlockPtr)> callback) override;
    void stop() override;
    [[nodiscard]] bool is_running() const noexcept override;
    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] SourceConfig config() const noexcept override;
    bool configure(const SourceConfig& config) override;

    bool pause() override { return false; }
    bool resume() override { return false; }
    [[nodiscard]] bool is_paused() const noexcept override { return false; }

    [[nodiscard]] std::string last_error() const override;
    void set_error_callback(ErrorCallback cb) override;

    [[nodiscard]] static bool is_hardware_supported() noexcept;
    [[nodiscard]] static uint32_t device_count() noexcept;

private:
    static void async_callback(unsigned char* buf, uint32_t len, void* ctx);
    void async_worker_loop(std::stop_token st, void* dev);
    void handle_async_samples(const uint8_t* data, size_t len);
    void handle_async_exit(int async_rc);
    [[nodiscard]] bool is_called_from_async_thread() const noexcept;
    void set_error(std::string message);
    void clear_error();

    mutable std::mutex lifecycle_mutex_;
    mutable std::mutex mutex_;
    mutable std::mutex error_mutex_;
    SourceConfig config_;
    std::shared_ptr<sdr::core::BufferPool> pool_;
    std::function<void(sdr::core::SampleBlockPtr)> sample_callback_;
    std::atomic<bool> is_running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> sequence_number_{0};
    std::atomic<bool> had_discontinuity_{false};
    std::jthread async_thread_;
    std::atomic<std::thread::id> async_thread_id_{};
    [[maybe_unused]] void* dev_handle_{nullptr};
    std::string last_error_;
    ErrorCallback error_callback_;
};

} // namespace sdr::source
