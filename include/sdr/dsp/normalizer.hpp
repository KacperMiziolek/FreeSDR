#pragma once

#include <cstdint>
#include <complex>
#include <cstddef>

namespace sdr::dsp {

/// Converts unsigned 8-bit interleaved I/Q bytes [I0, Q0, ...] to complex floats in [-1.0f, +1.0f].
/// Uses symmetric scaling (in - 127.5f) / 127.5f so 0 -> -1.0f and 255 -> +1.0f without DC bias.
inline void normalize_iq(const uint8_t* in, std::complex<float>* out, size_t num_samples) noexcept {
    constexpr float inv_scale = 1.0f / 127.5f;
    for (size_t i = 0; i < num_samples; ++i) {
        const float i_flt = (static_cast<float>(in[2 * i]) - 127.5f) * inv_scale;
        const float q_flt = (static_cast<float>(in[2 * i + 1]) - 127.5f) * inv_scale;
        out[i] = std::complex<float>(i_flt, q_flt);
    }
}

/// Converts signed 16-bit little-endian interleaved PCM I/Q samples to [-1.0f, +1.0f).
inline void normalize_iq_int16(const int16_t* in, std::complex<float>* out, size_t num_samples) noexcept {
    constexpr float inv_scale = 1.0f / 32768.0f;
    for (size_t i = 0; i < num_samples; ++i) {
        const float i_flt = static_cast<float>(in[2 * i]) * inv_scale;
        const float q_flt = static_cast<float>(in[2 * i + 1]) * inv_scale;
        out[i] = std::complex<float>(i_flt, q_flt);
    }
}

/// Converts 32-bit IEEE-754 float interleaved I/Q pairs to std::complex<float>.
inline void normalize_iq_float32(const float* in, std::complex<float>* out, size_t num_samples) noexcept {
    for (size_t i = 0; i < num_samples; ++i) {
        out[i] = std::complex<float>(in[2 * i], in[2 * i + 1]);
    }
}

} // namespace sdr::dsp
