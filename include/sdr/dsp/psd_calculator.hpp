#pragma once

#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>
#include <cstddef>

namespace sdr::dsp {

/// Power Spectral Density (PSD) calibration, fftshift, linear EMA averaging, and dBFS/Hz scaling.
///
/// Computes two-sided PSD P[k] = |X[k]|^2 / (Fs * S2) in FS^2/Hz where S2 = sum(w[n]^2).
/// EMA averaging runs in linear power before log conversion; averaging in dB would
/// underestimate Gaussian noise by ~2.51 dB due to Jensen's inequality.
class PsdCalculator {
public:
    static void compute_psd(const std::complex<float>* in_fft, size_t N, double Fs, float s2,
                            std::vector<float>& out_psd) {
        out_psd.resize(N);
        const float norm_factor = 1.0f / (static_cast<float>(Fs) * s2);
        for (size_t k = 0; k < N; ++k) {
            out_psd[k] = std::norm(in_fft[k]) * norm_factor;
        }
    }

    /// Rotates natural-order spectrum [0, +Fs/2), [-Fs/2, 0) so DC sits at index N/2.
    static void fftshift(std::vector<float>& psd) {
        const size_t half = psd.size() / 2;
        std::rotate(psd.begin(), psd.begin() + static_cast<std::ptrdiff_t>(half), psd.end());
    }

    /// Exponential moving average in linear power: P_avg = alpha * P + (1 - alpha) * P_prev.
    static void apply_ema(const std::vector<float>& new_psd, std::vector<float>& avg_psd,
                          float alpha, bool is_first_frame = false) {
        if (avg_psd.size() != new_psd.size() || is_first_frame) {
            avg_psd = new_psd;
            return;
        }
        for (size_t k = 0; k < new_psd.size(); ++k) {
            avg_psd[k] = alpha * new_psd[k] + (1.0f - alpha) * avg_psd[k];
        }
    }

    /// Converts linear PSD to dBFS/Hz, clamping inputs below epsilon to -200.0 dBFS/Hz.
    static void to_dbfs_hz(const std::vector<float>& psd_linear, std::vector<float>& psd_dbfs,
                           float epsilon = 1e-20f) {
        psd_dbfs.resize(psd_linear.size());
        for (size_t k = 0; k < psd_linear.size(); ++k) {
            const float val_in = psd_linear[k];
            const float val = (!std::isfinite(val_in) || val_in < epsilon) ? epsilon : val_in;
            float db = 10.0f * std::log10(val);
            if (!std::isfinite(db) || db < -200.0f) {
                db = -200.0f;
            }
            psd_dbfs[k] = db;
        }
    }
};

} // namespace sdr::dsp
