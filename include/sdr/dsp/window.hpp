#pragma once

#include <vector>
#include <complex>
#include <cmath>
#include <numbers>
#include <algorithm>
#include <cstddef>

namespace sdr::dsp {

enum class WindowType {
    Rectangular,
    Hann,
    Hamming,
    Blackman
};

/// Generate periodic discrete window coefficients and analytical energy sum S2.
///
/// For periodic DFT windowing:
/// - Hann: w[n] = 0.5 - 0.5*cos(2*pi*n/N), S2 = 0.375 * N
/// - Hamming: w[n] = 0.54 - 0.46*cos(2*pi*n/N), S2 = 0.3974 * N
/// - Blackman: w[n] = 0.42 - 0.50*cos(2*pi*n/N) + 0.08*cos(4*pi*n/N), S2 = 0.3046 * N
/// - Rectangular: w[n] = 1.0, S2 = N
inline void generate_window(WindowType type, size_t N, std::vector<float>& out_w, float& out_s2) {
    out_w.resize(N);
    const double two_pi = 2.0 * std::numbers::pi_v<double>;

    switch (type) {
    case WindowType::Rectangular:
        std::fill(out_w.begin(), out_w.end(), 1.0f);
        out_s2 = static_cast<float>(N);
        return;

    case WindowType::Hann:
        for (size_t n = 0; n < N; ++n) {
            out_w[n] = static_cast<float>(0.5 - 0.5 * std::cos(two_pi * static_cast<double>(n) / static_cast<double>(N)));
        }
        out_s2 = 0.375f * static_cast<float>(N);
        return;

    case WindowType::Hamming:
        for (size_t n = 0; n < N; ++n) {
            out_w[n] = static_cast<float>(0.54 - 0.46 * std::cos(two_pi * static_cast<double>(n) / static_cast<double>(N)));
        }
        out_s2 = 0.3974f * static_cast<float>(N);
        return;

    case WindowType::Blackman:
        for (size_t n = 0; n < N; ++n) {
            double angle = two_pi * static_cast<double>(n) / static_cast<double>(N);
            out_w[n] = static_cast<float>(0.42 - 0.50 * std::cos(angle) + 0.08 * std::cos(2.0 * angle));
        }
        out_s2 = 0.3046f * static_cast<float>(N);
        return;
    }
}

/// Apply window coefficients element-wise to complex input vector.
inline void apply_window(const std::complex<float>* in, const float* window, std::complex<float>* out, size_t N) noexcept {
    for (size_t i = 0; i < N; ++i) {
        out[i] = in[i] * window[i];
    }
}

} // namespace sdr::dsp
