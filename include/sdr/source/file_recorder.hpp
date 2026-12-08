#pragma once

#include "sdr/source/data_source.hpp"
#include "sdr/core/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

namespace sdr::source {

/// Writes raw unsigned 8-bit interleaved I/Q bytes to disk with companion JSON metadata.
class FileRecorder {
public:
    FileRecorder();
    ~FileRecorder();

    FileRecorder(const FileRecorder&) = delete;
    FileRecorder& operator=(const FileRecorder&) = delete;
    FileRecorder(FileRecorder&&) = delete;
    FileRecorder& operator=(FileRecorder&&) = delete;

    /// Opens iq_path for recording and snapshots config for companion JSON metadata.
    /// Returns false if already recording or if opening fails.
    bool start(const std::filesystem::path& iq_path, const SourceConfig& config);

    void write_block(const sdr::core::SampleBlockPtr& block);

    /// Flushes and closes the binary file and writes the companion .json metadata file.
    void stop();

    [[nodiscard]] bool is_recording() const noexcept;
    [[nodiscard]] uint64_t bytes_written() const noexcept;
    [[nodiscard]] bool has_error() const noexcept;

    void set_error(bool err = true) noexcept;
    [[nodiscard]] std::string last_error() const;

private:
    void write_block_locked(const uint8_t* data, size_t size);
    void write_metadata_json();
    void set_last_error(std::string message);

    mutable std::mutex mutex_;
    mutable std::mutex error_mutex_;
    std::ofstream file_;
    std::filesystem::path iq_path_;
    SourceConfig config_;
    std::string start_time_iso8601_;
    std::string last_error_;
    std::atomic<bool> is_recording_{false};
    std::atomic<bool> has_error_{false};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> discontinuities_{0};
    uint64_t last_sequence_number_{0};
    bool first_block_{true};
};

} // namespace sdr::source
