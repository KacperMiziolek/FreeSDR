#include "sdr/source/file_recorder.hpp"
#include <cerrno>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <system_error>

namespace sdr::source {

FileRecorder::FileRecorder() = default;

FileRecorder::~FileRecorder() {
    stop();
}

void FileRecorder::set_last_error(std::string message) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_ = std::move(message);
}

std::string FileRecorder::last_error() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return last_error_;
}

bool FileRecorder::start(const std::filesystem::path& iq_path, const SourceConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (is_recording_.load(std::memory_order_relaxed)) {
        return false;
    }

    if (iq_path.empty()) {
        has_error_.store(true, std::memory_order_relaxed);
        set_last_error("Recording failed: target .iq file path cannot be empty.");
        return false;
    }

    if (iq_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(iq_path.parent_path(), ec);
    }

    errno = 0;
    file_.clear();
    file_.open(iq_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!file_.is_open()) {
        const int open_errno = errno;
        has_error_.store(true, std::memory_order_relaxed);
        set_last_error("Failed to open recording file '" + iq_path.string() + "': " +
                       (open_errno != 0 ? std::generic_category().message(open_errno) : "unable to open file"));
        return false;
    }

    iq_path_ = iq_path;
    config_ = config;

    auto now = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    gmtime_r(&tt, &tm_utc);
    std::ostringstream ss;
    ss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    start_time_iso8601_ = ss.str();

    bytes_written_.store(0, std::memory_order_relaxed);
    discontinuities_.store(0, std::memory_order_relaxed);
    has_error_.store(false, std::memory_order_relaxed);
    set_last_error("");
    last_sequence_number_ = 0;
    first_block_ = true;
    is_recording_.store(true, std::memory_order_release);

    return true;
}

void FileRecorder::write_block_locked(const uint8_t* data, size_t size) {
    if (!data || size == 0) {
        return;
    }

    if (!is_recording_.load(std::memory_order_relaxed) || !file_.is_open()) {
        return;
    }

    errno = 0;
    file_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!file_) {
        const int write_errno = errno;
        set_last_error("Disk write failed for '" + iq_path_.string() + "': " +
                       (write_errno != 0 ? std::generic_category().message(write_errno) : "stream write error"));
        has_error_.store(true, std::memory_order_release);
        is_recording_.store(false, std::memory_order_release);
        return;
    }

    bytes_written_.fetch_add(size, std::memory_order_relaxed);
}

void FileRecorder::write_block(const sdr::core::SampleBlockPtr& block) {
    if (!block) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_recording_.load(std::memory_order_relaxed) || !file_.is_open()) {
        return;
    }

    if (!first_block_) {
        if (block->is_discontinuity || block->sequence_number != last_sequence_number_ + 1) {
            discontinuities_.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        first_block_ = false;
    }
    last_sequence_number_ = block->sequence_number;

    write_block_locked(block->data.data(), block->size);
}

void FileRecorder::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_recording_.load(std::memory_order_relaxed) && !file_.is_open()) {
        return;
    }

    is_recording_.store(false, std::memory_order_release);

    if (file_.is_open()) {
        errno = 0;
        file_.flush();
        const bool flush_failed = !file_;
        int io_errno = flush_failed ? errno : 0;

        if (!flush_failed) {
            errno = 0;
        }
        file_.close();
        const bool close_failed = !file_;
        if (!flush_failed && close_failed) {
            io_errno = errno;
        }

        if (flush_failed || close_failed) {
            has_error_.store(true, std::memory_order_release);
            if (last_error().empty()) {
                set_last_error("Disk write failed while closing '" + iq_path_.string() + "': " +
                               (io_errno != 0 ? std::generic_category().message(io_errno)
                                              : "stream flush/close error"));
            }
        }
    }

    write_metadata_json();
}

bool FileRecorder::is_recording() const noexcept {
    return is_recording_.load(std::memory_order_acquire);
}

uint64_t FileRecorder::bytes_written() const noexcept {
    return bytes_written_.load(std::memory_order_relaxed);
}

bool FileRecorder::has_error() const noexcept {
    return has_error_.load(std::memory_order_acquire);
}

void FileRecorder::set_error(bool err) noexcept {
    has_error_.store(err, std::memory_order_release);
}

void FileRecorder::write_metadata_json() {
    if (iq_path_.empty()) {
        return;
    }

    std::filesystem::path json_path = iq_path_.string() + ".json";
    std::ofstream json_file(json_path, std::ios::out | std::ios::trunc);
    if (!json_file.is_open()) {
        return;
    }

    json_file << "{\n"
              << "  \"format\": \"uint8_interleaved\",\n"
              << "  \"sample_rate\": " << std::fixed << std::setprecision(1) << config_.sample_rate << ",\n"
              << "  \"center_freq\": " << std::fixed << std::setprecision(1) << config_.center_freq << ",\n"
              << "  \"gain\": " << config_.gain << ",\n"
              << "  \"auto_gain\": " << (config_.auto_gain ? "true" : "false") << ",\n"
              << "  \"total_bytes\": " << bytes_written_.load(std::memory_order_relaxed) << ",\n"
              << "  \"discontinuities\": " << discontinuities_.load(std::memory_order_relaxed) << ",\n"
              << "  \"interrupted\": " << (has_error_.load(std::memory_order_relaxed) ? "true" : "false") << ",\n"
              << "  \"timestamp_iso8601\": \"" << start_time_iso8601_ << "\"\n"
              << "}\n";
}

} // namespace sdr::source
