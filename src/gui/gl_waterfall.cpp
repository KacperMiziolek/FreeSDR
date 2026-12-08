#include "sdr/gui/gl_waterfall.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sdr::gui {

namespace {

inline float clamp01(float v) noexcept {
    if (std::isnan(v)) return 0.0f;
    return std::max(0.0f, std::min(1.0f, v));
}

// Google Turbo colormap polynomial fit (Horner form).
RgbColor colormap_turbo(float x) noexcept {
    x = clamp01(x);
    const float r = 0.13572138f + x * (4.61539260f + x * (-42.66032258f + x * (132.13108234f + x * (-152.94239396f + x * 59.28637943f))));
    const float g = 0.09140261f + x * (2.19418839f + x * (4.84296658f + x * (-14.18503333f + x * (4.27729857f + x * 2.82956604f))));
    const float b = 0.10667330f + x * (12.64194608f + x * (-60.58204836f + x * (110.36276771f + x * (-89.90310912f + x * 27.34824973f))));

    return RgbColor{
        static_cast<uint8_t>(clamp01(r) * 255.0f),
        static_cast<uint8_t>(clamp01(g) * 255.0f),
        static_cast<uint8_t>(clamp01(b) * 255.0f),
        255
    };
}

RgbColor colormap_viridis(float x) noexcept {
    x = clamp01(x);
    const float r = -0.017f + x * (0.835f + x * (-0.463f + x * 0.612f));
    const float g = -0.005f + x * (0.013f + x * (2.052f + x * (-1.082f)));
    const float b = 0.283f + x * (1.411f + x * (-2.684f + x * 1.002f));

    return RgbColor{
        static_cast<uint8_t>(clamp01(r) * 255.0f),
        static_cast<uint8_t>(clamp01(g) * 255.0f),
        static_cast<uint8_t>(clamp01(b) * 255.0f),
        255
    };
}

RgbColor colormap_inferno(float x) noexcept {
    x = clamp01(x);
    const float r = 0.001f + x * (0.052f + x * (3.864f + x * (-2.936f)));
    const float g = 0.001f + x * (0.024f + x * (0.428f + x * 1.543f));
    const float b = 0.015f + x * (1.921f + x * (-4.212f + x * 2.358f));

    return RgbColor{
        static_cast<uint8_t>(clamp01(r) * 255.0f),
        static_cast<uint8_t>(clamp01(g) * 255.0f),
        static_cast<uint8_t>(clamp01(b) * 255.0f),
        255
    };
}

RgbColor colormap_grayscale(float x) noexcept {
    const uint8_t v = static_cast<uint8_t>(clamp01(x) * 255.0f);
    return RgbColor{v, v, v, 255};
}

} // namespace

GlWaterfall::GlWaterfall(size_t width, size_t height) {
    resize(width, height);
}

GlWaterfall::~GlWaterfall() = default;

void GlWaterfall::resize(size_t width, size_t height) {
    width_ = (width > 0) ? width : 4096;
    height_ = (height > 0) ? height : 512;
    head_row_ = 0;

    pixel_data_.assign(width_ * height_ * 4, 0);
    scratch_row_.resize(width_ * 4);
}

void GlWaterfall::set_range(float min_dbfs, float max_dbfs) noexcept {
    if (min_dbfs < max_dbfs) {
        min_dbfs_ = min_dbfs;
        max_dbfs_ = max_dbfs;
    }
}

void GlWaterfall::set_colormap(ColormapType colormap) noexcept {
    colormap_ = colormap;
}

RgbColor GlWaterfall::sample_colormap(ColormapType type, float normalized_val) noexcept {
    switch (type) {
        case ColormapType::Turbo:     return colormap_turbo(normalized_val);
        case ColormapType::Viridis:   return colormap_viridis(normalized_val);
        case ColormapType::Inferno:   return colormap_inferno(normalized_val);
        case ColormapType::Grayscale: return colormap_grayscale(normalized_val);
    }
    return colormap_turbo(normalized_val);
}

double GlWaterfall::time_span_seconds(size_t rows,
                                      size_t fft_size,
                                      double sample_rate_hz) noexcept {
    if (rows == 0 || fft_size == 0 || !std::isfinite(sample_rate_hz) || sample_rate_hz <= 0.0) {
        return 0.0;
    }
    const double span = (static_cast<double>(rows) * static_cast<double>(fft_size)) / sample_rate_hz;
    return std::isfinite(span) ? span : 0.0;
}

void GlWaterfall::push_row(std::span<const float> power_dbfs_hz) {
    if (power_dbfs_hz.empty()) {
        return;
    }

    const float range_span = (max_dbfs_ > min_dbfs_) ? (max_dbfs_ - min_dbfs_) : 1.0f;
    const float inv_range = 1.0f / range_span;

    const size_t in_size = power_dbfs_hz.size();

    if (in_size == width_) {
        for (size_t col = 0; col < width_; ++col) {
            const float p = power_dbfs_hz[col];
            const float norm = clamp01((p - min_dbfs_) * inv_range);
            const RgbColor c = sample_colormap(colormap_, norm);
            const size_t px = col * 4;
            scratch_row_[px + 0] = c.r;
            scratch_row_[px + 1] = c.g;
            scratch_row_[px + 2] = c.b;
            scratch_row_[px + 3] = c.a;
        }
    } else {
        for (size_t col = 0; col < width_; ++col) {
            const size_t src_idx = (col * in_size) / width_;
            const float p = power_dbfs_hz[std::min(src_idx, in_size - 1)];
            const float norm = clamp01((p - min_dbfs_) * inv_range);
            const RgbColor c = sample_colormap(colormap_, norm);
            const size_t px = col * 4;
            scratch_row_[px + 0] = c.r;
            scratch_row_[px + 1] = c.g;
            scratch_row_[px + 2] = c.b;
            scratch_row_[px + 3] = c.a;
        }
    }

    const size_t row_offset = head_row_ * width_ * 4;
    std::memcpy(&pixel_data_[row_offset], scratch_row_.data(), width_ * 4);

    head_row_ = (head_row_ + 1) % height_;
}

float GlWaterfall::uv_v_offset() const noexcept {
    if (height_ == 0) return 0.0f;
    return static_cast<float>(head_row_) / static_cast<float>(height_);
}

bool GlWaterfall::export_ppm(const std::string& filepath) const {
    if (width_ == 0 || height_ == 0 || pixel_data_.empty()) {
        return false;
    }

    FILE* fp = std::fopen(filepath.c_str(), "wb");
    if (!fp) {
        return false;
    }

    std::fprintf(fp, "P6\n%zu %zu\n255\n", width_, height_);

    // Write rows chronologically from oldest (head_row_) to newest (head_row_ - 1).
    std::vector<uint8_t> rgb_row(width_ * 3);
    for (size_t r = 0; r < height_; ++r) {
        const size_t cyclic_row = (head_row_ + r) % height_;
        const uint8_t* rgba = &pixel_data_[cyclic_row * width_ * 4];
        for (size_t c = 0; c < width_; ++c) {
            rgb_row[c * 3 + 0] = rgba[c * 4 + 0];
            rgb_row[c * 3 + 1] = rgba[c * 4 + 1];
            rgb_row[c * 3 + 2] = rgba[c * 4 + 2];
        }
        std::fwrite(rgb_row.data(), 1, rgb_row.size(), fp);
    }

    std::fclose(fp);
    return true;
}

bool GlWaterfall::export_bmp(const std::string& filepath) const {
    if (width_ == 0 || height_ == 0 || pixel_data_.empty()) {
        return false;
    }

    FILE* fp = std::fopen(filepath.c_str(), "wb");
    if (!fp) {
        return false;
    }

    const uint32_t w = static_cast<uint32_t>(width_);
    const uint32_t h = static_cast<uint32_t>(height_);
    const uint32_t row_stride = ((w * 3 + 3) / 4) * 4;
    const uint32_t image_size = row_stride * h;
    const uint32_t file_size = 54 + image_size;

    uint8_t file_header[14] = {
        'B', 'M',
        static_cast<uint8_t>(file_size & 0xFF),
        static_cast<uint8_t>((file_size >> 8) & 0xFF),
        static_cast<uint8_t>((file_size >> 16) & 0xFF),
        static_cast<uint8_t>((file_size >> 24) & 0xFF),
        0, 0, 0, 0,
        54, 0, 0, 0
    };

    uint8_t info_header[40] = {0};
    info_header[0] = 40;
    info_header[4] = static_cast<uint8_t>(w & 0xFF);
    info_header[5] = static_cast<uint8_t>((w >> 8) & 0xFF);
    info_header[6] = static_cast<uint8_t>((w >> 16) & 0xFF);
    info_header[7] = static_cast<uint8_t>((w >> 24) & 0xFF);

    // Negative height selects top-down DIB row order (oldest at top).
    const int32_t top_down_h = -static_cast<int32_t>(h);
    info_header[8] = static_cast<uint8_t>(top_down_h & 0xFF);
    info_header[9] = static_cast<uint8_t>((top_down_h >> 8) & 0xFF);
    info_header[10] = static_cast<uint8_t>((top_down_h >> 16) & 0xFF);
    info_header[11] = static_cast<uint8_t>((top_down_h >> 24) & 0xFF);

    info_header[12] = 1;
    info_header[14] = 24;
    info_header[20] = static_cast<uint8_t>(image_size & 0xFF);
    info_header[21] = static_cast<uint8_t>((image_size >> 8) & 0xFF);
    info_header[22] = static_cast<uint8_t>((image_size >> 16) & 0xFF);
    info_header[23] = static_cast<uint8_t>((image_size >> 24) & 0xFF);

    std::fwrite(file_header, 1, sizeof(file_header), fp);
    std::fwrite(info_header, 1, sizeof(info_header), fp);

    std::vector<uint8_t> bgr_row(row_stride, 0);
    for (size_t r = 0; r < height_; ++r) {
        const size_t cyclic_row = (head_row_ + r) % height_;
        const uint8_t* rgba = &pixel_data_[cyclic_row * width_ * 4];
        for (size_t c = 0; c < width_; ++c) {
            bgr_row[c * 3 + 0] = rgba[c * 4 + 2]; // B
            bgr_row[c * 3 + 1] = rgba[c * 4 + 1]; // G
            bgr_row[c * 3 + 2] = rgba[c * 4 + 0]; // R
        }
        std::fwrite(bgr_row.data(), 1, row_stride, fp);
    }

    std::fclose(fp);
    return true;
}

} // namespace sdr::gui
