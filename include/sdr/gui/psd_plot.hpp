#pragma once

#include "sdr/dsp/dsp_pipeline.hpp"
#include <cstddef>
#include <vector>

namespace sdr::gui {

struct PsdPeakInfo {
    double freq_mhz{0.0};
    float power_dbfs_hz{-200.0f};
    size_t bin_index{0};
};

/// Interactive PSD trace manager computing frequency axis, peak hold, and median noise floor.
class PsdPlot {
public:
    PsdPlot();
    ~PsdPlot() = default;

    void update(const sdr::dsp::PsdFrame& frame);
    void reset_peak_hold();

    [[nodiscard]] const std::vector<double>& freq_axis_mhz() const noexcept { return freq_mhz_; }
    [[nodiscard]] const std::vector<float>& power_dbfs_hz() const noexcept { return power_; }
    [[nodiscard]] const std::vector<float>& peak_hold_dbfs_hz() const noexcept { return peak_hold_; }
    [[nodiscard]] const PsdPeakInfo& peak_info() const noexcept { return peak_; }
    [[nodiscard]] float noise_floor_estimate() const noexcept { return noise_floor_; }

    [[nodiscard]] double x_min_mhz() const noexcept { return x_min_mhz_; }
    [[nodiscard]] double x_max_mhz() const noexcept { return x_max_mhz_; }

private:
    void compute_peak_and_noise_floor();

    std::vector<double> freq_mhz_;
    std::vector<float> power_;
    std::vector<float> peak_hold_;
    mutable std::vector<float> noise_scratch_;

    PsdPeakInfo peak_{};
    float noise_floor_{-150.0f};

    double x_min_mhz_{0.0};
    double x_max_mhz_{0.0};
};

} // namespace sdr::gui
