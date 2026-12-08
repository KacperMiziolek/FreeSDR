#pragma once

#include "sdr/gui/app.hpp"

#include <array>
#include <cstddef>

struct GLFWwindow;

namespace sdr::gui {

/// Native GLFW / OpenGL 3.3 desktop window rendering Dear ImGui controls,
/// ImPlot PSD charts, and the cyclic OpenGL waterfall spectrogram.
class DesktopWindow {
public:
    explicit DesktopWindow(SdrApp& app);
    ~DesktopWindow();

    DesktopWindow(const DesktopWindow&) = delete;
    DesktopWindow& operator=(const DesktopWindow&) = delete;
    DesktopWindow(DesktopWindow&&) = delete;
    DesktopWindow& operator=(DesktopWindow&&) = delete;

    /// Initializes GLFW, OpenGL 3.3 Core, Dear ImGui, and ImPlot; returns false if no display is available.
    bool init(int width = 1400, int height = 900, const char* title = "SDR Signal Processing & Visualization (C++20)");

    void run();

private:
    void setup_opengl_texture();
    void update_opengl_texture();
    void register_waterfall_colormaps();
    [[nodiscard]] int implot_colormap_for(ColormapType type) const noexcept;
    void render_imgui_frame();

    void render_menu_bar();
    void render_error_banner();
    void render_source_section();
    void render_file_player_section();
    void render_tuning_and_dsp_section();
    void render_waterfall_controls_section();
    void render_telemetry_section();
    void render_visualization_panel();

    SdrApp& app_;
    GLFWwindow* window_{nullptr};
    unsigned int waterfall_texture_{0};
    size_t last_texture_width_{0};
    size_t last_texture_height_{0};
    bool implot_initialized_{false};
    std::array<int, 4> waterfall_colormaps_{-1, -1, -1, -1};
};

int sdr_viewer_main(int argc, char* argv[]);

} // namespace sdr::gui
