#pragma once

#include "sdr/source/data_source.hpp"
#include "sdr/core/buffer_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

namespace sdr::source {

/// Metadata parsed from a RIFF/WAVE (.wav) SDR baseband recording.
struct WavHeaderInfo {
    bool is_wav{false};
    uint16_t audio_format{0};     ///< 1 = PCM integer, 3 = IEEE 754 float
    uint16_t num_channels{2};     ///< 2 = Stereo (I/Q), 1 = Mono
    uint32_t sample_rate{0};
    uint16_t bits_per_sample{8};
    uint64_t center_freq_hz{0};   ///< From 'auxi' chunk or filename; 0 if absent
    uint64_t data_offset{0};
    uint64_t data_size{0};
};

/// Replays raw unsigned 8-bit interleaved .iq files and RIFF/WAVE (.wav) baseband recordings.
class FileSource : public IDataSource {
public:
    explicit FileSource(std::shared_ptr<sdr::core::BufferPool> pool = nullptr,
                        const SourceConfig& config = SourceConfig{});
    ~FileSource() override;

    FileSource(const FileSource&) = delete;
    FileSource& operator=(const FileSource&) = delete;
    FileSource(FileSource&&) = delete;
    FileSource& operator=(FileSource&&) = delete;

    bool open(const std::filesystem::path& iq_path);
    void set_loop(bool enable) noexcept;
    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] WavHeaderInfo wav_header() const noexcept;

    bool start(std::function<void(sdr::core::SampleBlockPtr)> callback) override;
    void stop() override;
    [[nodiscard]] bool is_running() const noexcept override;
    [[nodiscard]] std::string name() const noexcept override;
    [[nodiscard]] SourceConfig config() const noexcept override;
    bool configure(const SourceConfig& config) override;

    bool pause() override;
    bool resume() override;
    [[nodiscard]] bool is_paused() const noexcept override;

    [[nodiscard]] std::string last_error() const override;
    void set_error_callback(ErrorCallback cb) override;

private:
    bool parse_wav_header(std::string& err_out);
    static uint64_t parse_freq_from_filename(const std::string& filename) noexcept;
    bool seek_to_data_start_locked();
    size_t read_wav_converted_locked(uint8_t* buffer, size_t max_bytes, bool& stream_error);
    size_t read_block_locked(uint8_t* buffer, size_t max_bytes, bool& stream_error);
    size_t read_block_with_status(uint8_t* buffer, size_t max_bytes, bool& stream_error, std::string& err_msg);
    void notify_error(const std::string& message);
    void clear_error();
    void worker_loop(std::stop_token st, std::function<void(sdr::core::SampleBlockPtr)> callback);

    mutable std::mutex lifecycle_mutex_;
    mutable std::mutex mutex_;
    mutable std::mutex error_mutex_;
    mutable std::mutex pace_mutex_;
    mutable std::mutex pause_mutex_;
    std::condition_variable_any cv_pace_;
    std::condition_variable_any cv_pause_;

    std::ifstream file_;
    std::filesystem::path iq_path_;
    SourceConfig config_;
    std::shared_ptr<sdr::core::BufferPool> pool_;

    WavHeaderInfo wav_info_{};
    sdr::core::SampleFormat sample_format_{sdr::core::SampleFormat::Uint8Interleaved};
    uint64_t data_offset_{0};
    uint64_t data_size_{0};
    uint64_t data_bytes_read_{0};
    std::vector<uint8_t> convert_scratch_;

    std::atomic<bool> is_running_{false};
    std::atomic<bool> is_paused_{false};
    std::atomic<bool> loop_enabled_{false};
    bool had_discontinuity_{false};

    std::jthread worker_thread_;
    uint64_t sequence_number_{0};

    std::string last_error_;
    ErrorCallback error_callback_;
};

} // namespace sdr::source
