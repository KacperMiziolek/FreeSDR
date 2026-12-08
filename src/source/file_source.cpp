#include "sdr/source/file_source.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace {

uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<unsigned int>(p[0]) | (static_cast<unsigned int>(p[1]) << 8U));
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

bool has_stream_io_error(const std::ifstream& f) noexcept {
    return f.bad() || (f.fail() && !f.eof());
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

namespace sdr::source {

FileSource::FileSource(std::shared_ptr<sdr::core::BufferPool> pool,
                       const SourceConfig& config)
    : config_(config), pool_(std::move(pool)) {
    if (!std::isfinite(config_.sample_rate) || config_.sample_rate <= 0.0) {
        throw std::invalid_argument("FileSource: sample_rate must be positive");
    }
    if (!pool_) {
        pool_ = std::make_shared<sdr::core::BufferPool>(32, sdr::core::SampleBlock::CAPACITY);
    }
}

FileSource::~FileSource() {
    stop();
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_.close();
    }
}

uint64_t FileSource::parse_freq_from_filename(const std::string& filename) noexcept {
    // Parse center frequency tokens from SDR filenames (e.g. *_100000000Hz_IQ.wav, 99500kHz.wav).
    for (size_t i = 0; i < filename.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(filename[i]))) {
            continue;
        }
        size_t j = i;
        uint64_t val = 0;
        while (j < filename.size() && std::isdigit(static_cast<unsigned char>(filename[j]))) {
            val = val * 10 + static_cast<uint64_t>(filename[j] - '0');
            ++j;
        }
        const std::string rem = filename.substr(j, 3);
        if (rem.size() >= 2 && (rem.substr(0, 2) == "Hz" || rem.substr(0, 2) == "hz" || rem.substr(0, 2) == "HZ")) {
            if (val >= 100'000 && val <= 6'000'000'000ULL) {
                return val;
            }
        } else if (rem == "kHz" || rem == "khz" || rem == "KHZ") {
            if (val >= 100 && val <= 6'000'000ULL) {
                return val * 1'000ULL;
            }
        } else if (rem == "MHz" || rem == "mhz" || rem == "MHZ") {
            if (val >= 1 && val <= 6'000ULL) {
                return val * 1'000'000ULL;
            }
        }
        i = j;
    }
    return 0;
}

bool FileSource::parse_wav_header(std::string& err_out) {
    // Parse RIFF/WAVE header ('fmt ', optional SDR 'auxi' metadata, and 'data' payload bounds).
    uint8_t riff_hdr[12];
    file_.clear();
    file_.seekg(0, std::ios::beg);
    file_.read(reinterpret_cast<char*>(riff_hdr), 12);
    if (file_.gcount() != 12) {
        err_out = "Invalid WAV file '" + iq_path_.string() + "': file too small (" +
                  std::to_string(file_.gcount()) + " bytes, expected at least 12-byte RIFF/WAVE header)";
        return false;
    }

    const bool is_riff = (std::memcmp(riff_hdr, "RIFF", 4) == 0) || (std::memcmp(riff_hdr, "RF64", 4) == 0);
    const bool is_wave = (std::memcmp(riff_hdr + 8, "WAVE", 4) == 0);
    if (!is_riff || !is_wave) {
        err_out = "Invalid RIFF/WAVE header in '" + iq_path_.string() +
                  "': expected 'RIFF'/'RF64' and 'WAVE' identifiers";
        return false;
    }

    bool found_fmt = false;
    bool found_data = false;
    WavHeaderInfo info{};
    info.is_wav = true;

    while (file_.good() && !found_data) {
        uint8_t chunk_hdr[8];
        file_.read(reinterpret_cast<char*>(chunk_hdr), 8);
        if (has_stream_io_error(file_)) {
            err_out = "Stream read error while reading WAV chunk header in '" + iq_path_.string() + "'";
            return false;
        }
        if (file_.gcount() != 8) {
            break;
        }

        const uint32_t chunk_size = read_le32(chunk_hdr + 4);
        const auto chunk_start = file_.tellg();
        if (chunk_start < 0) {
            err_out = "Stream read error while querying WAV chunk offset in '" + iq_path_.string() + "'";
            return false;
        }

        if (std::memcmp(chunk_hdr, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                err_out = "Invalid WAV 'fmt ' chunk: size " + std::to_string(chunk_size) +
                          " is smaller than 16 bytes";
                return false;
            }
            if (chunk_size > 16U * 1024U * 1024U) {
                err_out = "Invalid WAV 'fmt ' chunk: size " + std::to_string(chunk_size) +
                          " exceeds maximum supported size";
                return false;
            }
            std::vector<uint8_t> fmt_buf(chunk_size);
            file_.read(reinterpret_cast<char*>(fmt_buf.data()), static_cast<std::streamsize>(chunk_size));
            if (has_stream_io_error(file_)) {
                err_out = "Stream read error while reading WAV 'fmt ' chunk in '" + iq_path_.string() + "'";
                return false;
            }
            if (static_cast<uint32_t>(file_.gcount()) != chunk_size) {
                err_out = "Truncated WAV file: unexpected EOF while reading 'fmt ' chunk";
                return false;
            }

            info.audio_format = read_le16(fmt_buf.data());
            info.num_channels = read_le16(fmt_buf.data() + 2);
            info.sample_rate = read_le32(fmt_buf.data() + 4);
            info.bits_per_sample = read_le16(fmt_buf.data() + 14);

            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE)
            if (info.audio_format == 0xFFFE) {
                if (chunk_size < 40) {
                    err_out = "Truncated WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk (expected at least 40 bytes)";
                    return false;
                }
                info.audio_format = read_le16(fmt_buf.data() + 24);
            }

            if (info.sample_rate == 0) {
                err_out = "Invalid WAV sample rate: 0 Hz (must be positive)";
                return false;
            }
            if (info.num_channels != 1 && info.num_channels != 2) {
                err_out = "Unsupported WAV channel count: " + std::to_string(info.num_channels) +
                          " (supported: 1 Mono or 2 Stereo I/Q)";
                return false;
            }
            if (info.audio_format != 1 && info.audio_format != 3) {
                err_out = "Unsupported WAV audio format: " + std::to_string(info.audio_format) +
                          " (supported: 1 PCM, 3 IEEE float)";
                return false;
            }

            const bool valid_pcm = (info.audio_format == 1) &&
                (info.bits_per_sample == 8 || info.bits_per_sample == 16 ||
                 info.bits_per_sample == 24 || info.bits_per_sample == 32);
            const bool valid_float = (info.audio_format == 3) && (info.bits_per_sample == 32);
            if (!valid_pcm && !valid_float) {
                err_out = "Unsupported WAV bit depth: " + std::to_string(info.bits_per_sample) +
                          "-bit for format " + std::to_string(info.audio_format) +
                          " (supported: 8/16/24/32-bit PCM, 32-bit IEEE float)";
                return false;
            }

            found_fmt = true;
        } else if (std::memcmp(chunk_hdr, "auxi", 4) == 0) {
            // Winrad/HDSDR/SDR# 'auxi' chunk: two 16-byte SYSTEMTIME structs followed by uint32_t CenterFreq (Hz) at offset 32.
            if (chunk_size <= 1024U * 1024U) {
                std::vector<uint8_t> auxi_buf(chunk_size);
                file_.read(reinterpret_cast<char*>(auxi_buf.data()), static_cast<std::streamsize>(chunk_size));
                if (static_cast<uint32_t>(file_.gcount()) == chunk_size && chunk_size >= 36) {
                    const uint32_t center_freq_lo = read_le32(auxi_buf.data() + 32);
                    if (center_freq_lo > 0) {
                        info.center_freq_hz = static_cast<uint64_t>(center_freq_lo);
                    }
                }
            } else {
                file_.seekg(chunk_start + static_cast<std::streamoff>(chunk_size), std::ios::beg);
            }
        } else if (std::memcmp(chunk_hdr, "data", 4) == 0) {
            info.data_offset = static_cast<uint64_t>(chunk_start);
            info.data_size = static_cast<uint64_t>(chunk_size);
            found_data = true;
            break;
        } else {
            // Skip unknown chunk (RIFF word-boundary padding is applied below for all non-data chunks)
            const std::streamoff skip = static_cast<std::streamoff>(chunk_size);
            file_.seekg(chunk_start + skip, std::ios::beg);
        }

        if (!found_data && (chunk_size & 1U)) {
            file_.seekg(1, std::ios::cur);
        }
    }

    if (!found_fmt && !found_data) {
        err_out = "Invalid WAV file: missing required 'fmt ' and 'data' chunks";
        return false;
    }
    if (!found_fmt) {
        err_out = "Invalid WAV file: missing required 'fmt ' chunk";
        return false;
    }
    if (!found_data) {
        err_out = "Invalid WAV file: missing required 'data' chunk";
        return false;
    }

    const uint64_t in_bytes_per_frame =
        static_cast<uint64_t>(info.num_channels) * (static_cast<uint64_t>(info.bits_per_sample) / 8U);
    if (info.data_size == 0) {
        err_out = "WAV file '" + iq_path_.string() + "' has an empty 'data' payload (0 bytes)";
        return false;
    }
    if (info.data_size < in_bytes_per_frame) {
        err_out = "WAV file '" + iq_path_.string() + "' 'data' payload (" +
                  std::to_string(info.data_size) + " bytes) is smaller than one sample frame";
        return false;
    }

    file_.clear();
    file_.seekg(0, std::ios::end);
    const auto file_end_pos = file_.tellg();
    if (file_end_pos < 0 || static_cast<uint64_t>(file_end_pos) <= info.data_offset) {
        err_out = "Truncated WAV file: 'data' chunk payload offset exceeds file size";
        return false;
    }

    if (info.center_freq_hz == 0) {
        info.center_freq_hz = parse_freq_from_filename(iq_path_.filename().string());
    }

    wav_info_ = info;
    data_offset_ = info.data_offset;
    data_size_ = info.data_size;
    data_bytes_read_ = 0;

    if (info.audio_format == 1 && info.bits_per_sample == 8) {
        sample_format_ = sdr::core::SampleFormat::Uint8Interleaved;
    } else if (info.audio_format == 1 && info.bits_per_sample == 16) {
        sample_format_ = sdr::core::SampleFormat::Int16Interleaved;
    } else {
        // 24-bit PCM, 32-bit int PCM, and 32-bit IEEE float all produce Float32Interleaved blocks
        sample_format_ = sdr::core::SampleFormat::Float32Interleaved;
    }

    config_.sample_rate = static_cast<double>(info.sample_rate);
    if (info.center_freq_hz > 0) {
        config_.center_freq = static_cast<double>(info.center_freq_hz);
    }

    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_offset_), std::ios::beg);
    if (!file_.good()) {
        err_out = "Stream read error while seeking to WAV 'data' payload in '" + iq_path_.string() + "'";
        return false;
    }
    return true;
}

bool FileSource::open(const std::filesystem::path& iq_path) {
    std::string pending_err;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (file_.is_open()) {
            file_.close();
        }

        wav_info_ = WavHeaderInfo{};
        sample_format_ = sdr::core::SampleFormat::Uint8Interleaved;
        data_offset_ = 0;
        data_size_ = 0;
        data_bytes_read_ = 0;
        iq_path_.clear();

        if (iq_path.empty()) {
            pending_err = "Cannot open file: empty path";
        } else {
            std::error_code ec;
            if (std::filesystem::is_directory(iq_path, ec)) {
                pending_err = "Cannot open file '" + iq_path.string() + "': path is a directory";
            } else {
                errno = 0;
                file_.open(iq_path, std::ios::binary | std::ios::in);
                const int open_errno = errno;
                if (!file_.is_open()) {
                    const std::string detail = (open_errno != 0)
                        ? std::generic_category().message(open_errno)
                        : "unable to open file";
                    pending_err = "Failed to open file '" + iq_path.string() + "': " + detail;
                } else {
                    iq_path_ = iq_path;

                    uint8_t magic[12]{};
                    errno = 0;
                    file_.read(reinterpret_cast<char*>(magic), 12);
                    const std::streamsize n = file_.gcount();
                    if (has_stream_io_error(file_)) {
                        pending_err = "Stream read error while reading '" + iq_path_.string() + "'";
                        file_.close();
                        iq_path_.clear();
                    } else {
                        file_.clear();
                        file_.seekg(0, std::ios::end);
                        const auto end_pos = file_.tellg();
                        file_.clear();
                        file_.seekg(0, std::ios::beg);

                        const bool has_riff_wave = (n == 12) &&
                            ((std::memcmp(magic, "RIFF", 4) == 0) || (std::memcmp(magic, "RF64", 4) == 0)) &&
                            (std::memcmp(magic + 8, "WAVE", 4) == 0);

                        const auto ext = iq_path.extension().string();
                        const bool is_wav_ext = (ext == ".wav" || ext == ".WAV");

                        if (has_riff_wave || is_wav_ext) {
                            if (n < 12) {
                                pending_err = "Invalid WAV file '" + iq_path_.string() + "': file too small (" +
                                              std::to_string(n) + " bytes, expected at least 12-byte RIFF/WAVE header)";
                                file_.close();
                                iq_path_.clear();
                            } else if (!parse_wav_header(pending_err)) {
                                file_.close();
                                iq_path_.clear();
                            }
                        } else {
                            const uint64_t file_len = (end_pos > 0) ? static_cast<uint64_t>(end_pos) : 0ULL;
                            if (file_len == 0) {
                                pending_err = "Raw I/Q file '" + iq_path_.string() + "' is empty (0 bytes)";
                                file_.close();
                                iq_path_.clear();
                            } else if (file_len < 2) {
                                pending_err = "Raw I/Q file '" + iq_path_.string() + "' is too small (" +
                                              std::to_string(file_len) +
                                              " byte; minimum 2 bytes for 1 complex I/Q sample)";
                                file_.close();
                                iq_path_.clear();
                            }
                        }
                    }
                }
            }
        }
    }

    if (!pending_err.empty()) {
        notify_error(pending_err);
        return false;
    }

    clear_error();
    return true;
}

bool FileSource::seek_to_data_start_locked() {
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_offset_), std::ios::beg);
    if (!file_.good()) {
        return false;
    }
    data_bytes_read_ = 0;
    return true;
}

size_t FileSource::read_wav_converted_locked(uint8_t* buffer, size_t max_bytes, bool& stream_error) {
    stream_error = false;
    // Convert mono or 24/32-bit PCM WAV streams on the fly into stereo SampleFormat blocks.
    const size_t out_bytes_per_complex = (sample_format_ == sdr::core::SampleFormat::Uint8Interleaved) ? 2 :
                                         (sample_format_ == sdr::core::SampleFormat::Int16Interleaved) ? 4 : 8;
    const size_t max_complex_samples = max_bytes / out_bytes_per_complex;
    if (max_complex_samples == 0) {
        return 0;
    }

    const size_t in_bytes_per_frame = static_cast<size_t>(wav_info_.num_channels) * (wav_info_.bits_per_sample / 8U);
    if (in_bytes_per_frame == 0) {
        return 0;
    }

    size_t frames_to_read = max_complex_samples;
    if (data_size_ > 0) {
        const uint64_t rem_bytes = (data_bytes_read_ < data_size_) ? (data_size_ - data_bytes_read_) : 0;
        const size_t rem_frames = static_cast<size_t>(rem_bytes / in_bytes_per_frame);
        if (rem_frames == 0 && loop_enabled_.load(std::memory_order_relaxed)) {
            if (has_stream_io_error(file_) || !seek_to_data_start_locked()) {
                stream_error = true;
                return 0;
            }
            frames_to_read = static_cast<size_t>(
                std::min<uint64_t>(frames_to_read, data_size_ / in_bytes_per_frame));
        } else {
            frames_to_read = std::min(frames_to_read, rem_frames);
        }
    }

    if (frames_to_read == 0) {
        return 0;
    }

    size_t raw_bytes_needed = frames_to_read * in_bytes_per_frame;
    if (convert_scratch_.size() < raw_bytes_needed) {
        convert_scratch_.resize(raw_bytes_needed);
    }

    errno = 0;
    file_.read(reinterpret_cast<char*>(convert_scratch_.data()), static_cast<std::streamsize>(raw_bytes_needed));
    if (has_stream_io_error(file_)) {
        stream_error = true;
        return 0;
    }
    std::streamsize got = file_.gcount();
    if (got <= 0 && loop_enabled_.load(std::memory_order_relaxed)) {
        if (!seek_to_data_start_locked()) {
            stream_error = true;
            return 0;
        }
        if (data_size_ > 0) {
            frames_to_read = static_cast<size_t>(
                std::min<uint64_t>(max_complex_samples, data_size_ / in_bytes_per_frame));
            raw_bytes_needed = frames_to_read * in_bytes_per_frame;
            if (convert_scratch_.size() < raw_bytes_needed) {
                convert_scratch_.resize(raw_bytes_needed);
            }
        }
        errno = 0;
        file_.read(reinterpret_cast<char*>(convert_scratch_.data()), static_cast<std::streamsize>(raw_bytes_needed));
        if (has_stream_io_error(file_)) {
            stream_error = true;
            return 0;
        }
        got = file_.gcount();
    }
    if (got <= 0) {
        return 0;
    }

    const size_t frames_got = static_cast<size_t>(got) / in_bytes_per_frame;
    data_bytes_read_ += frames_got * in_bytes_per_frame;

    const uint8_t* src = convert_scratch_.data();
    const bool stereo = (wav_info_.num_channels == 2);

    if (wav_info_.bits_per_sample == 8 && wav_info_.audio_format == 1) {
        // Mono 8-bit -> Stereo Uint8Interleaved (Q = 128)
        for (size_t i = 0; i < frames_got; ++i) {
            buffer[2 * i]     = src[i];
            buffer[2 * i + 1] = 128;
        }
        return frames_got * 2;
    } else if (wav_info_.bits_per_sample == 16 && wav_info_.audio_format == 1) {
        // Mono 16-bit -> Stereo Int16Interleaved (Q = 0)
        constexpr int16_t zero_q = 0;
        for (size_t i = 0; i < frames_got; ++i) {
            std::memcpy(buffer + i * 4, src + i * 2, sizeof(int16_t));
            std::memcpy(buffer + i * 4 + 2, &zero_q, sizeof(int16_t));
        }
        return frames_got * 4;
    } else if (wav_info_.bits_per_sample == 24 && wav_info_.audio_format == 1) {
        // 24-bit signed PCM -> Float32Interleaved
        constexpr float inv_24 = 1.0f / 8388608.0f;
        for (size_t i = 0; i < frames_got; ++i) {
            const uint8_t* p = src + i * in_bytes_per_frame;
            const int32_t i_val = static_cast<int32_t>(
                static_cast<uint32_t>(p[0]) |
                (static_cast<uint32_t>(p[1]) << 8U) |
                (static_cast<uint32_t>(p[2]) << 16U) |
                ((p[2] & 0x80U) ? 0xFF000000U : 0U));
            int32_t q_val = 0;
            if (stereo) {
                q_val = static_cast<int32_t>(
                    static_cast<uint32_t>(p[3]) |
                    (static_cast<uint32_t>(p[4]) << 8U) |
                    (static_cast<uint32_t>(p[5]) << 16U) |
                    ((p[5] & 0x80U) ? 0xFF000000U : 0U));
            }
            const float i_flt = static_cast<float>(i_val) * inv_24;
            const float q_flt = static_cast<float>(q_val) * inv_24;
            std::memcpy(buffer + i * 8, &i_flt, sizeof(float));
            std::memcpy(buffer + i * 8 + 4, &q_flt, sizeof(float));
        }
        return frames_got * 8;
    } else if (wav_info_.bits_per_sample == 32 && wav_info_.audio_format == 1) {
        // 32-bit signed integer PCM -> Float32Interleaved
        constexpr float inv_32 = 1.0f / 2147483648.0f;
        for (size_t i = 0; i < frames_got; ++i) {
            const uint8_t* p = src + i * in_bytes_per_frame;
            const int32_t i_raw = static_cast<int32_t>(read_le32(p));
            const int32_t q_raw = stereo ? static_cast<int32_t>(read_le32(p + 4)) : 0;
            const float i_flt = static_cast<float>(i_raw) * inv_32;
            const float q_flt = stereo ? (static_cast<float>(q_raw) * inv_32) : 0.0f;
            std::memcpy(buffer + i * 8, &i_flt, sizeof(float));
            std::memcpy(buffer + i * 8 + 4, &q_flt, sizeof(float));
        }
        return frames_got * 8;
    } else if (wav_info_.bits_per_sample == 32 && wav_info_.audio_format == 3) {
        // Mono 32-bit IEEE float -> Stereo Float32Interleaved
        constexpr float zero_q = 0.0f;
        for (size_t i = 0; i < frames_got; ++i) {
            std::memcpy(buffer + i * 8, src + i * sizeof(float), sizeof(float));
            std::memcpy(buffer + i * 8 + 4, &zero_q, sizeof(float));
        }
        return frames_got * 8;
    }

    return 0;
}

size_t FileSource::read_block_locked(uint8_t* buffer, size_t max_bytes, bool& stream_error) {
    stream_error = false;
    if (!file_.is_open()) {
        return 0;
    }

    if (wav_info_.is_wav) {
        const bool is_direct_stereo = (wav_info_.num_channels == 2) &&
            ((wav_info_.audio_format == 1 && (wav_info_.bits_per_sample == 8 || wav_info_.bits_per_sample == 16)) ||
             (wav_info_.audio_format == 3 && wav_info_.bits_per_sample == 32));

        if (!is_direct_stereo) {
            return read_wav_converted_locked(buffer, max_bytes, stream_error);
        }

        const size_t sample_align = (sample_format_ == sdr::core::SampleFormat::Uint8Interleaved) ? 2 :
                                    (sample_format_ == sdr::core::SampleFormat::Int16Interleaved) ? 4 : 8;
        max_bytes -= (max_bytes % sample_align);
        if (max_bytes == 0) {
            return 0;
        }

        auto read_chunk_bounded = [&](uint8_t* dst, size_t want) -> size_t {
            if (data_size_ > 0) {
                const uint64_t rem = (data_bytes_read_ < data_size_) ? (data_size_ - data_bytes_read_) : 0;
                want = static_cast<size_t>(std::min<uint64_t>(want, rem));
            }
            if (want == 0) {
                return 0;
            }
            errno = 0;
            file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(want));
            if (has_stream_io_error(file_)) {
                stream_error = true;
                return 0;
            }
            const auto got = static_cast<size_t>(std::max<std::streamsize>(0, file_.gcount()));
            data_bytes_read_ += got;
            return got;
        };

        size_t bytes_read = read_chunk_bounded(buffer, max_bytes);
        if (stream_error) {
            return 0;
        }

        if (loop_enabled_.load(std::memory_order_relaxed) &&
            (bytes_read == 0 ||
             (bytes_read < max_bytes && (file_.eof() || (data_size_ > 0 && data_bytes_read_ >= data_size_))))) {
            if (!seek_to_data_start_locked()) {
                stream_error = true;
                return 0;
            }
            bytes_read += read_chunk_bounded(buffer + bytes_read, max_bytes - bytes_read);
            if (stream_error) {
                return 0;
            }
        }

        bytes_read -= (bytes_read % sample_align);
        return bytes_read;
    }

    max_bytes -= (max_bytes % 2);
    if (max_bytes == 0) {
        return 0;
    }

    auto read_raw_iq = [&](uint8_t* dst, size_t want) -> size_t {
        errno = 0;
        file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(want));
        if (has_stream_io_error(file_)) {
            stream_error = true;
            return 0;
        }
        return static_cast<size_t>(std::max<std::streamsize>(0, file_.gcount()));
    };

    size_t bytes_read = read_raw_iq(buffer, max_bytes);
    if (stream_error) {
        return 0;
    }

    if (loop_enabled_.load(std::memory_order_relaxed) &&
        (bytes_read == 0 || (bytes_read < max_bytes && file_.eof()))) {
        if (!seek_to_data_start_locked()) {
            stream_error = true;
            return 0;
        }
        bytes_read += read_raw_iq(buffer + bytes_read, max_bytes - bytes_read);
        if (stream_error) {
            return 0;
        }
    }

    if (bytes_read == 0) {
        return 0;
    }

    bytes_read -= (bytes_read % 2);
    return bytes_read;
}

size_t FileSource::read_block_with_status(uint8_t* buffer,
                                          size_t max_bytes,
                                          bool& stream_error,
                                          std::string& err_msg) {
    stream_error = false;
    err_msg.clear();
    if (!buffer || max_bytes == 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!file_.is_open()) {
        return 0;
    }

    const size_t bytes_read = read_block_locked(buffer, max_bytes, stream_error);
    if (stream_error) {
        const int err = errno;
        err_msg = "Stream read error while reading '" + iq_path_.string() + "'";
        if (err != 0) {
            err_msg += ": " + std::generic_category().message(err);
        }
        return 0;
    }
    return bytes_read;
}

void FileSource::set_loop(bool enable) noexcept {
    loop_enabled_.store(enable, std::memory_order_relaxed);
}

bool FileSource::is_open() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return file_.is_open();
}

WavHeaderInfo FileSource::wav_header() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return wav_info_;
}

bool FileSource::start(std::function<void(sdr::core::SampleBlockPtr)> callback) {
    if (!callback) {
        notify_error("Cannot start FileSource: null sample callback");
        return false;
    }

    std::string pending_err;
    bool notify = false;
    {
        std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);

        std::jthread old_thread;
        bool open_missing = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_running_.load(std::memory_order_relaxed)) {
                pending_err = "FileSource is already running";
                notify = true;
            } else if (!file_.is_open()) {
                open_missing = true;
                if (last_error().empty()) {
                    pending_err = "Cannot start FileSource: no file is open";
                    notify = true;
                }
            } else if (worker_thread_.joinable()) {
                old_thread = std::move(worker_thread_);
            }
        }

        if (!notify && !open_missing) {
            stop_and_join_thread(old_thread);

            std::lock_guard<std::mutex> lock(mutex_);
            sequence_number_ = 0;
            had_discontinuity_ = false;
            is_paused_.store(false, std::memory_order_release);
            is_running_.store(true, std::memory_order_release);
            clear_error();
            worker_thread_ = std::jthread([this, cb = std::move(callback)](std::stop_token st) {
                worker_loop(st, cb);
            });
            return true;
        }
    }

    if (notify && !pending_err.empty()) {
        notify_error(pending_err);
    }
    return false;
}

void FileSource::stop() {
    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);

    bool was_running = false;
    {
        std::lock_guard<std::mutex> pace_lock(pace_mutex_);
        was_running = is_running_.exchange(false, std::memory_order_acq_rel);
        if (was_running) {
            is_paused_.store(false, std::memory_order_release);
        }
    }
    if (was_running) {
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

bool FileSource::is_running() const noexcept {
    return is_running_.load(std::memory_order_acquire);
}

std::string FileSource::name() const noexcept {
    return "Paced I/Q File Player";
}

SourceConfig FileSource::config() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

bool FileSource::configure(const SourceConfig& config) {
    if (!std::isfinite(config.sample_rate) || config.sample_rate <= 0.0) {
        notify_error("Invalid sample rate: must be finite and positive");
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }
    clear_error();
    return true;
}

bool FileSource::pause() {
    if (!is_running_.load(std::memory_order_acquire)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> pace_lock(pace_mutex_);
        is_paused_.store(true, std::memory_order_release);
    }
    cv_pace_.notify_all();
    return true;
}

bool FileSource::resume() {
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

bool FileSource::is_paused() const noexcept {
    return is_paused_.load(std::memory_order_acquire);
}

std::string FileSource::last_error() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return last_error_;
}

void FileSource::set_error_callback(ErrorCallback cb) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    error_callback_ = std::move(cb);
}

void FileSource::notify_error(const std::string& message) {
    ErrorCallback cb;
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        last_error_ = message;
        cb = error_callback_;
    }
    if (cb) {
        cb(message);
    }
}

void FileSource::clear_error() {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_.clear();
}

void FileSource::worker_loop(std::stop_token st, std::function<void(sdr::core::SampleBlockPtr)> callback) {
    constexpr size_t READ_CHUNK_BYTES = 65536;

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
        sdr::core::SampleFormat current_format = sdr::core::SampleFormat::Uint8Interleaved;
        std::shared_ptr<sdr::core::BufferPool> local_pool;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            current_sample_rate = config_.sample_rate;
            current_format = sample_format_;
            local_pool = pool_;
        }

        auto block = local_pool ? local_pool->acquire() : nullptr;
        if (!block) {
            had_discontinuity_ = true;
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        bool stream_error = false;
        std::string err_msg;
        const size_t bytes_read = read_block_with_status(
            block->data.data(), READ_CHUNK_BYTES, stream_error, err_msg);
        if (bytes_read == 0) {
            // Clean EOF (looping disabled) or stream I/O error: stop streaming
            is_running_.store(false, std::memory_order_release);
            if (stream_error) {
                notify_error(err_msg);
            }
            break;
        }

        block->size = bytes_read;
        block->sample_format = current_format;
        block->sequence_number = sequence_number_++;
        block->timestamp = std::chrono::steady_clock::now();
        block->is_discontinuity = had_discontinuity_;
        had_discontinuity_ = false;

        const size_t sample_count = block->complex_sample_count();
        double block_duration_sec = (std::isfinite(current_sample_rate) && current_sample_rate > 0.0)
            ? (static_cast<double>(sample_count) / current_sample_rate)
            : 0.0;
        if (std::isnan(block_duration_sec)) {
            block_duration_sec = 0.0;
        } else {
            block_duration_sec = std::clamp(block_duration_sec, 0.0, 10.0);
        }
        const auto block_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(block_duration_sec));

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
