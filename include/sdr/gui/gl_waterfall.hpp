#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sdr::gui {

enum class ColormapType {
    Turbo,
    Viridis,
    Inferno,
    Grayscale
};

struct RgbColor {
    uint8_t r{0};
    uint8_t g{0};
    uint8_t b{0};
    uint8_t a{255};
};

/// 2D cyclic RGBA8 waterfall spectrogram buffer with O(1) row insertion.
/// New rows overwrite head_row_ % height_ and UV V-coordinates wrap via GL_REPEAT.
class GlWaterfall {
public:
    GlWaterfall(size_t width = 4096, size_t height = 512);
    ~GlWaterfall();

    GlWaterfall(const GlWaterfall&) = delete;
    GlWaterfall& operator=(const GlWaterfall&) = delete;
    GlWaterfall(GlWaterfall&&) = delete;
    GlWaterfall& operator=(GlWaterfall&&) = delete;

    void resize(size_t width, size_t height);
    void set_range(float min_dbfs, float max_dbfs) noexcept;
    void set_colormap(ColormapType colormap) noexcept;

    /// Maps a centered [-Fs/2, +Fs/2) PSD row into the cyclic RGBA8 buffer.
    void push_row(std::span<const float> power_dbfs_hz);

    /// Normalized vertical UV offset in [0.0, 1.0] for cyclic GL_REPEAT texture sampling.
    [[nodiscard]] float uv_v_offset() const noexcept;

    [[nodiscard]] size_t width() const noexcept { return width_; }
    [[nodiscard]] size_t height() const noexcept { return height_; }
    [[nodiscard]] const std::vector<uint8_t>& pixel_data() const noexcept { return pixel_data_; }

    bool export_bmp(const std::string& filepath) const;
    bool export_ppm(const std::string& filepath) const;

    static RgbColor sample_colormap(ColormapType type, float normalized_val) noexcept;

    /// Computes sample-derived waterfall span in seconds (rows * fft_size / sample_rate_hz).
    [[nodiscard]] static double time_span_seconds(size_t rows,
                                                  size_t fft_size,
                                                  double sample_rate_hz) noexcept;

private:
    size_t width_{4096};
    size_t height_{512};
    size_t head_row_{0};

    float min_dbfs_{-140.0f};
    float max_dbfs_{-20.0f};
    ColormapType colormap_{ColormapType::Turbo};

    std::vector<uint8_t> pixel_data_; // RGBA8 format: width * height * 4 bytes
    std::vector<uint8_t> scratch_row_; // 1 row of RGBA8 pixels
};

} // namespace sdr::gui
