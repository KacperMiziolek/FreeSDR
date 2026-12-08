#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sdr::core {

/// Supported interleaved I/Q binary encodings stored in SampleBlock::data.
enum class SampleFormat : uint8_t {
    Uint8Interleaved = 0,   ///< Unsigned 8-bit I/Q [0..255], 2 bytes per complex sample
    Int16Interleaved = 1,   ///< Signed 16-bit little-endian I/Q [-32768..32767], 4 bytes per complex sample
    Float32Interleaved = 2  ///< IEEE-754 float I/Q [-1.0..+1.0], 8 bytes per complex sample
};

/// Pooled block of raw I/Q bytes and acquisition metadata.
/// Placed on a 64-byte boundary to match CPU cache lines.
struct alignas(64) SampleBlock {
    /// Default payload capacity in bytes (32,768 complex 8-bit I/Q samples).
    static constexpr size_t CAPACITY = 65536;

    std::vector<uint8_t> data;
    size_t size{0};
    uint64_t sequence_number{0};
    std::chrono::steady_clock::time_point timestamp{};

    /// True when an upstream gap or buffer drop occurred before this block.
    bool is_discontinuity{false};
    SampleFormat sample_format{SampleFormat::Uint8Interleaved};

    /// Intrusive free-list pointer managed by BufferPool.
    SampleBlock* next_free{nullptr};

    [[nodiscard]] constexpr size_t bytes_per_complex_sample() const noexcept {
        switch (sample_format) {
            case SampleFormat::Int16Interleaved:   return 4;
            case SampleFormat::Float32Interleaved: return 8;
            case SampleFormat::Uint8Interleaved:
            default:                               return 2;
        }
    }

    [[nodiscard]] constexpr size_t complex_sample_count() const noexcept {
        return size / bytes_per_complex_sample();
    }
};

/// Shared handle whose custom deleter returns the SampleBlock to its BufferPool.
using SampleBlockPtr = std::shared_ptr<SampleBlock>;

} // namespace sdr::core
