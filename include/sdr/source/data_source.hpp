#pragma once

#include <functional>
#include <string>
#include "sdr/core/types.hpp"

namespace sdr::source {

/// Acquisition parameters shared across SDR data sources.
struct SourceConfig {
    double sample_rate{2'400'000.0};
    double center_freq{100'000'000.0};
    double gain{0.0};
    bool auto_gain{true};
};

/// Callback invoked when a source reports an error, possibly from a worker thread.
using ErrorCallback = std::function<void(const std::string& error_message)>;

/// Abstract interface for asynchronous I/Q sample sources.
class IDataSource {
public:
    virtual ~IDataSource() = default;

    /// Starts asynchronous acquisition, delivering blocks to callback from a worker thread.
    virtual bool start(std::function<void(sdr::core::SampleBlockPtr)> callback) = 0;

    /// Stops acquisition and joins background worker threads.
    virtual void stop() = 0;

    [[nodiscard]] virtual bool is_running() const noexcept = 0;
    [[nodiscard]] virtual std::string name() const noexcept = 0;
    [[nodiscard]] virtual SourceConfig config() const noexcept = 0;

    /// Applies updated acquisition parameters; returns false if out of range or unsupported.
    virtual bool configure(const SourceConfig& config) = 0;

    virtual bool pause() { return false; }
    virtual bool resume() { return false; }
    [[nodiscard]] virtual bool is_paused() const noexcept { return false; }

    [[nodiscard]] virtual std::string last_error() const { return ""; }

    /// Registers an error callback; callbacks may execute on a worker thread and must not block.
    virtual void set_error_callback(ErrorCallback cb) { (void)cb; }
};

} // namespace sdr::source
