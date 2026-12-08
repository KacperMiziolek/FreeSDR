#include "sdr/gui/psd_plot.hpp"

#include <algorithm>
#include <cmath>

namespace sdr::gui {

PsdPlot::PsdPlot() = default;

void PsdPlot::reset_peak_hold() {
    peak_hold_.clear();
}

void PsdPlot::update(const sdr::dsp::PsdFrame& frame) {
    const size_t n = frame.power_dbfs_hz.size();
    if (n == 0) {
        return;
    }

    if (freq_mhz_.size() != n) {
        freq_mhz_.resize(n);
    }

    const double f_step = frame.sample_rate / static_cast<double>(n);
    const double f_start = frame.center_freq - (frame.sample_rate * 0.5);

    for (size_t i = 0; i < n; ++i) {
        freq_mhz_[i] = (f_start + static_cast<double>(i) * f_step) * 1e-6;
    }

    x_min_mhz_ = f_start * 1e-6;
    x_max_mhz_ = (f_start + frame.sample_rate) * 1e-6;

    if (power_.size() != n) {
        power_.resize(n);
    }
    std::copy(frame.power_dbfs_hz.begin(), frame.power_dbfs_hz.end(), power_.begin());

    if (peak_hold_.size() != n) {
        peak_hold_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            peak_hold_[i] = std::isfinite(power_[i]) ? power_[i] : -200.0f;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const float p = std::isfinite(power_[i]) ? power_[i] : -200.0f;
            const float prev = std::isfinite(peak_hold_[i]) ? peak_hold_[i] : -200.0f;
            peak_hold_[i] = std::max(p, prev);
        }
    }

    compute_peak_and_noise_floor();
}

void PsdPlot::compute_peak_and_noise_floor() {
    if (power_.empty()) {
        peak_ = PsdPeakInfo{};
        noise_floor_ = -150.0f;
        return;
    }

    size_t max_idx = 0;
    float max_p = -200.0f;
    bool found_finite = false;

    for (size_t i = 0; i < power_.size(); ++i) {
        const float p = power_[i];
        if (!std::isfinite(p)) {
            continue;
        }
        if (!found_finite || p > max_p) {
            max_p = p;
            max_idx = i;
            found_finite = true;
        }
    }

    if (!found_finite) {
        max_idx = 0;
        max_p = -200.0f;
    }

    peak_.bin_index = max_idx;
    peak_.power_dbfs_hz = max_p;
    peak_.freq_mhz = (max_idx < freq_mhz_.size()) ? freq_mhz_[max_idx] : 0.0;

    // Approximate noise floor as the median of powers (0 steady-state heap allocations)
    const size_t n = power_.size();
    if (noise_scratch_.size() != n) {
        noise_scratch_.resize(n);
    }
    for (size_t i = 0; i < n; ++i) {
        const float val = power_[i];
        noise_scratch_[i] = std::isfinite(val) ? val : -200.0f;
    }

    std::nth_element(noise_scratch_.begin(),
                     noise_scratch_.begin() + static_cast<std::ptrdiff_t>(n / 2),
                     noise_scratch_.end());
    noise_floor_ = noise_scratch_[n / 2];
}

} // namespace sdr::gui
