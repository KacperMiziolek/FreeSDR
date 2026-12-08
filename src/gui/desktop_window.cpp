#if defined(__APPLE__)
#ifndef GL_SILENCE_DEPRECATION
#define GL_SILENCE_DEPRECATION
#endif
#endif

#include "sdr/gui/desktop_window.hpp"
#include "sdr/dsp/avx2_fft.hpp"
#include "sdr/dsp/fft_engine.hpp"
#include "sdr/source/rtl_sdr_source.hpp"

#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace sdr::gui {

static_assert(std::is_same_v<ImPlotColormap, int>);

namespace {
std::string trim_whitespace(std::string_view sv) {
    const size_t first = sv.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return "";
    }
    const size_t last = sv.find_last_not_of(" \t\r\n");
    return std::string(sv.substr(first, last - first + 1));
}

bool parse_unsigned_long_arg(std::string_view raw, unsigned long& out) {
    const std::string trimmed = trim_whitespace(raw);
    if (trimmed.empty() || trimmed.front() == '-') {
        return false;
    }
    try {
        size_t pos = 0;
        const unsigned long val = std::stoul(trimmed, &pos, 10);
        if (pos != trimmed.size()) {
            return false;
        }
        out = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_double_arg(std::string_view raw, double& out) {
    const std::string trimmed = trim_whitespace(raw);
    if (trimmed.empty()) {
        return false;
    }
    try {
        size_t pos = 0;
        const double val = std::stod(trimmed, &pos);
        if (pos != trimmed.size()) {
            return false;
        }
        out = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::atomic<bool> g_shutdown_requested{false};

void viewer_signal_handler(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

struct SignalHandlerGuard {
    using HandlerFn = void (*)(int);
    HandlerFn prev_int{SIG_ERR};
    HandlerFn prev_term{SIG_ERR};

    explicit SignalHandlerGuard(HandlerFn handler) noexcept {
        g_shutdown_requested.store(false, std::memory_order_relaxed);
        prev_int = std::signal(SIGINT, handler);
        prev_term = std::signal(SIGTERM, handler);
    }

    ~SignalHandlerGuard() {
        if (prev_int != SIG_ERR) {
            std::signal(SIGINT, prev_int);
        }
        if (prev_term != SIG_ERR) {
            std::signal(SIGTERM, prev_term);
        }
    }

    SignalHandlerGuard(const SignalHandlerGuard&) = delete;
    SignalHandlerGuard& operator=(const SignalHandlerGuard&) = delete;
};

std::pair<double, double> waterfall_freq_bounds_mhz(double center_freq_hz,
                                                    double sample_rate_hz) noexcept {
    const double safe_fc = std::isfinite(center_freq_hz) ? center_freq_hz : 0.0;
    const double safe_fs = (std::isfinite(sample_rate_hz) && sample_rate_hz > 0.0) ? sample_rate_hz : 0.0;
    const double x_min_mhz = (safe_fc - safe_fs * 0.5) * 1e-6;
    const double x_max_mhz = (safe_fc + safe_fs * 0.5) * 1e-6;
    return {x_min_mhz, x_max_mhz};
}
} // namespace

DesktopWindow::DesktopWindow(SdrApp& app)
    : app_(app) {}

DesktopWindow::~DesktopWindow() {
    if (waterfall_texture_ != 0) {
        glDeleteTextures(1, &waterfall_texture_);
        waterfall_texture_ = 0;
    }

    if (implot_initialized_) {
        ImPlot::DestroyContext();
        implot_initialized_ = false;
        waterfall_colormaps_.fill(-1);
    }

    if (window_ != nullptr) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();

        glfwDestroyWindow(window_);
        glfwTerminate();
        window_ = nullptr;
    }
}

bool DesktopWindow::init(int width, int height, const char* title) {
    glfwSetErrorCallback([](int error, const char* desc) {
        std::cerr << "[GLFW Error " << error << "]: " << desc << std::endl;
    });

    if (!glfwInit()) {
        std::cerr << "[Error] Failed to initialize GLFW." << std::endl;
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

    window_ = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!window_) {
        std::cerr << "[Error] Failed to create GLFW window (check DISPLAY or WAYLAND_DISPLAY)." << std::endl;
        glfwTerminate();
        return false;
    }

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    implot_initialized_ = true;
    register_waterfall_colormaps();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.ItemSpacing = ImVec2(8.0f, 6.0f);

    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    setup_opengl_texture();

    return true;
}

void DesktopWindow::register_waterfall_colormaps() {
    if (!implot_initialized_) {
        return;
    }

    struct ColormapSpec {
        ColormapType type;
        const char* name;
    };
    constexpr std::array<ColormapSpec, 4> kSpecs = {{
        {ColormapType::Turbo,     "SdrTurbo"},
        {ColormapType::Viridis,   "SdrViridis"},
        {ColormapType::Inferno,   "SdrInferno"},
        {ColormapType::Grayscale, "SdrGrayscale"}
    }};

    constexpr int kLutSize = 256;
    std::array<ImVec4, static_cast<size_t>(kLutSize)> lut{};

    for (size_t idx = 0; idx < kSpecs.size(); ++idx) {
        const ImPlotColormap existing = ImPlot::GetColormapIndex(kSpecs[idx].name);
        if (existing != -1) {
            waterfall_colormaps_[idx] = existing;
            continue;
        }

        for (int i = 0; i < kLutSize; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kLutSize - 1);
            const RgbColor c = GlWaterfall::sample_colormap(kSpecs[idx].type, t);
            lut[static_cast<size_t>(i)] = ImVec4(
                static_cast<float>(c.r) / 255.0f,
                static_cast<float>(c.g) / 255.0f,
                static_cast<float>(c.b) / 255.0f,
                static_cast<float>(c.a) / 255.0f
            );
        }
        waterfall_colormaps_[idx] = ImPlot::AddColormap(kSpecs[idx].name, lut.data(), kLutSize, false);
    }
}

int DesktopWindow::implot_colormap_for(ColormapType type) const noexcept {
    size_t idx = 0;
    switch (type) {
        case ColormapType::Turbo:     idx = 0; break;
        case ColormapType::Viridis:   idx = 1; break;
        case ColormapType::Inferno:   idx = 2; break;
        case ColormapType::Grayscale: idx = 3; break;
    }
    const int cmap = waterfall_colormaps_[idx];
    return (cmap >= 0) ? cmap : 0;
}

void DesktopWindow::setup_opengl_texture() {
    if (waterfall_texture_ != 0) {
        glDeleteTextures(1, &waterfall_texture_);
        waterfall_texture_ = 0;
    }

    const size_t w = app_.waterfall().width();
    const size_t h = app_.waterfall().height();

    glGenTextures(1, &waterfall_texture_);
    glBindTexture(GL_TEXTURE_2D, waterfall_texture_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT); // Cyclic vertical wrap

    const auto& pixels = app_.waterfall().pixel_data();
    if (!pixels.empty()) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                     0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    } else {
        std::vector<uint8_t> black(w * h * 4, 0);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                     0, GL_RGBA, GL_UNSIGNED_BYTE, black.data());
    }

    last_texture_width_ = w;
    last_texture_height_ = h;
}

void DesktopWindow::update_opengl_texture() {
    const size_t w = app_.waterfall().width();
    const size_t h = app_.waterfall().height();

    if (w != last_texture_width_ || h != last_texture_height_ || waterfall_texture_ == 0) {
        setup_opengl_texture();
        return;
    }

    const auto& pixels = app_.waterfall().pixel_data();
    if (!pixels.empty()) {
        glBindTexture(GL_TEXTURE_2D, waterfall_texture_);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                        GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    }
}

void DesktopWindow::render_menu_bar() {
    const auto& d = app_.telemetry().data();
    if (ImGui::BeginMenuBar()) {
        ImGui::TextColored(ImVec4(0.3f, 0.9f, 0.4f, 1.0f), "[SDR Real-Time DSP Viewer]");
        ImGui::Separator();
        const std::string active_engine = app_.active_fft_engine_name();
        ImGui::Text("FFT Engine: %s", active_engine.c_str());
        ImGui::Separator();
        ImGui::Text("FPS: %.1f", d.rendering_fps.load(std::memory_order_relaxed));
        ImGui::Separator();
        ImGui::Text("Throughput: %.2f Msps", d.input_throughput_sps.load(std::memory_order_relaxed) / 1e6f);
        ImGui::EndMenuBar();
    }
}

void DesktopWindow::render_error_banner() {
    const UiErrorStatus err = app_.error_status();
    if (!err.has_error()) {
        return;
    }

    const bool is_warning = (err.severity == ErrorSeverity::Warning);
    const ImVec4 bg_col = is_warning
        ? ImVec4(0.32f, 0.22f, 0.04f, 0.92f)
        : ImVec4(0.38f, 0.08f, 0.08f, 0.94f);
    const ImVec4 border_col = is_warning
        ? ImVec4(0.95f, 0.72f, 0.15f, 1.0f)
        : ImVec4(0.95f, 0.28f, 0.28f, 1.0f);
    const ImVec4 text_col = is_warning
        ? ImVec4(1.0f, 0.88f, 0.45f, 1.0f)
        : ImVec4(1.0f, 0.75f, 0.75f, 1.0f);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, bg_col);
    ImGui::PushStyleColor(ImGuiCol_Border, border_col);

    if (ImGui::BeginChild("ErrorBanner", ImVec2(0.0f, 0.0f),
                          ImGuiChildFlags_Border | ImGuiChildFlags_AutoResizeY)) {
        const float dismiss_w = 88.0f;
        const float text_wrap_w = std::max(120.0f, ImGui::GetContentRegionAvail().x - dismiss_w - 16.0f);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + text_wrap_w);
        ImGui::TextColored(text_col, "%s %s",
                           is_warning ? "[WARNING]" : "[ERROR]",
                           err.message.c_str());
        ImGui::PopTextWrapPos();

        ImGui::SameLine(std::max(10.0f, ImGui::GetWindowContentRegionMax().x - dismiss_w));
        if (ImGui::Button("Dismiss", ImVec2(dismiss_w, 0.0f))) {
            app_.clear_error();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
}

void DesktopWindow::render_source_section() {
    const auto& ui = app_.control_panels().state();
    const bool can_tune = app_.control_panels().can_tune_acquisition() && !app_.is_recording();

    ImGui::TextColored(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), "1. Signal Source & Acquisition");
    ImGui::Separator();

    const char* source_names[] = {
        "Synthetic: Single Tone",
        "Synthetic: Dual Tone",
        "Synthetic: Gaussian Noise",
        "File Player (.wav / .iq)",
        "RTL-SDR Tuner (Hardware)"
    };
    int current_src = static_cast<int>(ui.source_type);

    ImGui::BeginDisabled(!can_tune);
    if (ImGui::Combo("Source", &current_src, source_names, IM_ARRAYSIZE(source_names))) {
        const bool was_running = app_.is_running();
        if (was_running) {
            app_.stop();
        }
        if (app_.switch_source(static_cast<SourceSelection>(current_src)) && was_running) {
            app_.start();
        }
    }
    ImGui::EndDisabled();

    if (ui.source_type == SourceSelection::RtlSdrHardware) {
        if (!sdr::source::RtlSdrSource::is_hardware_supported()) {
            ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.25f, 1.0f),
                               "RTL-SDR driver disabled (-DENABLE_RTLSDR=OFF)");
        } else {
            const uint32_t dev_cnt = sdr::source::RtlSdrSource::device_count();
            if (dev_cnt == 0) {
                ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.25f, 1.0f),
                                   "RTL-SDR hardware: No devices detected");
            } else {
                ImGui::TextColored(ImVec4(0.4f, 0.95f, 0.5f, 1.0f),
                                   "RTL-SDR hardware: %u device(s) detected", dev_cnt);
            }
        }
    }

    ImGui::Spacing();
    if (!app_.is_running()) {
        if (ImGui::Button("START STREAM", ImVec2(140, 35))) {
            app_.start();
        }
    } else {
        if (ImGui::Button("STOP STREAM", ImVec2(140, 35))) {
            app_.stop();
        }
        ImGui::SameLine();
        const bool paused = app_.is_paused();
        if (ImGui::Button(paused ? "RESUME" : "PAUSE", ImVec2(80, 35))) {
            app_.set_paused(!paused);
        }
    }

    ImGui::SameLine();
    if (!app_.is_running()) {
        ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "STOPPED");
    } else if (app_.is_paused()) {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "PAUSED");
    } else {
        ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.3f, 1.0f), "RUNNING");
    }
}

void DesktopWindow::render_file_player_section() {
    const auto& ui = app_.control_panels().state();
    if (ui.source_type != SourceSelection::FileReplay) {
        return;
    }

    const bool can_tune = app_.control_panels().can_tune_acquisition() && !app_.is_recording();

    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.3f, 1.0f), "External File Player (.wav / .iq)");
    ImGui::Separator();

    static char path_buf[512] = {0};
    static std::string last_synced_path;
    if (last_synced_path != ui.playback_file_path) {
        std::strncpy(path_buf, ui.playback_file_path.c_str(), sizeof(path_buf) - 1);
        path_buf[sizeof(path_buf) - 1] = '\0';
        last_synced_path = ui.playback_file_path;
    }

    ImGui::BeginDisabled(!can_tune);
    ImGui::InputText("File", path_buf, sizeof(path_buf));
    if (ImGui::Button("Load File (.wav / .iq)", ImVec2(180, 26))) {
        const std::string trimmed = trim_whitespace(path_buf);
        if (trimmed.empty()) {
            app_.report_error("Playback failed: file path cannot be empty.", ErrorSeverity::Error);
        } else if (app_.open_playback_file(trimmed)) {
            last_synced_path = ui.playback_file_path;
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    bool loop_val = ui.playback_loop;
    if (ImGui::Checkbox("Loop", &loop_val)) {
        app_.set_playback_loop(loop_val);
    }

    const std::filesystem::path current_dir = std::filesystem::current_path();
    {
        std::error_code dir_ec;
        if (std::filesystem::exists(current_dir, dir_ec) && !dir_ec &&
            std::filesystem::is_directory(current_dir, dir_ec) && !dir_ec) {
            std::vector<std::filesystem::path> found_files;
            for (std::filesystem::directory_iterator it(current_dir, dir_ec), end;
                 !dir_ec && it != end;
                 it.increment(dir_ec)) {
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const auto ext = it->path().extension().string();
                if (ext == ".wav" || ext == ".WAV" || ext == ".iq") {
                    found_files.push_back(it->path());
                }
            }
            if (!found_files.empty()) {
                std::sort(found_files.begin(), found_files.end());
                ImGui::TextDisabled("Quick select (%s):", current_dir.filename().empty()
                                    ? current_dir.string().c_str()
                                    : current_dir.filename().string().c_str());
                ImGui::BeginDisabled(!can_tune);
                for (const auto& fpath : found_files) {
                    const std::string fname = fpath.filename().string();
                    if (ImGui::SmallButton(fname.c_str())) {
                        app_.open_playback_file(fpath.string());
                        last_synced_path.clear();
                    }
                }
                ImGui::EndDisabled();
            }
        }
    }

    const auto wav = app_.current_wav_header();
    if (wav.is_wav) {
        ImGui::TextColored(ImVec4(0.5f, 0.95f, 0.6f, 1.0f),
                           "Format: WAV %s %u-bit (%u ch)",
                           (wav.audio_format == 3 ? "Float" : "PCM"),
                           wav.bits_per_sample, wav.num_channels);
        ImGui::Text("Header Fs: %.3f Msps | Data: %.1f MB",
                    wav.sample_rate / 1e6,
                    static_cast<double>(wav.data_size) / (1024.0 * 1024.0));
        if (wav.center_freq_hz > 0) {
            ImGui::Text("Center Freq (auxi/name): %.3f MHz",
                        static_cast<double>(wav.center_freq_hz) / 1e6);
        }
    }
}

void DesktopWindow::render_tuning_and_dsp_section() {
    auto& ui = app_.control_panels().state();
    const bool can_tune = app_.control_panels().can_tune_acquisition() && !app_.is_recording();

    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), "2. Tuning & DSP Parameters");
    ImGui::Separator();

    ImGui::BeginDisabled(!can_tune);
    float center_mhz = static_cast<float>(ui.center_freq_hz / 1e6);
    if (ImGui::SliderFloat("Center Freq [MHz]", &center_mhz, 24.0f, 1766.0f, "%.3f MHz")) {
        const double new_fc = static_cast<double>(center_mhz) * 1e6;
        std::string err;
        if (!ControlPanels::validate_acquisition_params(ui.sample_rate_hz, new_fc, err)) {
            app_.report_error(err, ErrorSeverity::Error);
        } else {
            app_.reconfigure_acquisition(ui.sample_rate_hz, new_fc, ui.gain_db, ui.auto_gain);
        }
    }

    float sample_msps = static_cast<float>(ui.sample_rate_hz / 1e6);
    if (ImGui::SliderFloat("Sample Rate [Msps]", &sample_msps, 0.05f, 10.0f, "%.2f Msps")) {
        const double new_fs = static_cast<double>(sample_msps) * 1e6;
        std::string err;
        if (!ControlPanels::validate_acquisition_params(new_fs, ui.center_freq_hz, err)) {
            app_.report_error(err, ErrorSeverity::Error);
        } else {
            app_.reconfigure_acquisition(new_fs, ui.center_freq_hz, ui.gain_db, ui.auto_gain);
        }
    }

    if (ui.source_type == SourceSelection::RtlSdrHardware) {
        bool auto_gain = ui.auto_gain;
        if (ImGui::Checkbox("Auto Gain", &auto_gain)) {
            app_.reconfigure_acquisition(ui.sample_rate_hz, ui.center_freq_hz, ui.gain_db, auto_gain);
        }
        if (!auto_gain) {
            float gain_db = static_cast<float>(ui.gain_db);
            if (ImGui::SliderFloat("Gain [dB]", &gain_db, 0.0f, 49.6f, "%.1f dB")) {
                app_.reconfigure_acquisition(ui.sample_rate_hz, ui.center_freq_hz,
                                             static_cast<double>(gain_db), false);
            }
        }
    }
    ImGui::EndDisabled();

    constexpr std::array<size_t, 5> FFT_SIZE_VALUES = { 1024, 2048, 4096, 8192, 16384 };
    const char* fft_size_labels[] = { "1024", "2048", "4096", "8192", "16384" };
    int fft_idx = 2;
    for (size_t i = 0; i < FFT_SIZE_VALUES.size(); ++i) {
        if (ui.fft_size == FFT_SIZE_VALUES[i]) {
            fft_idx = static_cast<int>(i);
            break;
        }
    }
    if (ImGui::Combo("FFT Size", &fft_idx, fft_size_labels, IM_ARRAYSIZE(fft_size_labels))) {
        const size_t new_size = FFT_SIZE_VALUES[static_cast<size_t>(fft_idx)];
        app_.reconfigure_dsp(new_size, ui.window_type, ui.ema_alpha);
    }

    struct EngineEntry {
        sdr::dsp::FftEngineKind kind;
        const char* label;
        bool available;
        const char* unavailable_reason;
    };
    const bool avx2_ok = sdr::dsp::is_avx2_supported();
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
    constexpr bool fftw_ok = true;
#else
    constexpr bool fftw_ok = false;
#endif
    const std::array<EngineEntry, 4> engine_entries = {{
        {sdr::dsp::FftEngineKind::Basic,         "Basic (Radix-2 DIT)",   true,    ""},
        {sdr::dsp::FftEngineKind::PlannedScalar, "Planned Scalar (SoA)",  true,    ""},
        {sdr::dsp::FftEngineKind::Avx2,          "AVX2 + FMA (SoA)",      avx2_ok, "Host CPU/OS lacks AVX2 + FMA + OSXSAVE support"},
        {sdr::dsp::FftEngineKind::Fftw,          "FFTW3 (fftwf)",         fftw_ok, "FFTW3 backend disabled (-DENABLE_FFTW=OFF)"}
    }};

    const char* current_engine_label = "Unknown";
    for (const auto& entry : engine_entries) {
        if (entry.kind == ui.fft_engine) {
            current_engine_label = entry.label;
            break;
        }
    }

    if (ImGui::BeginCombo("FFT Engine", current_engine_label)) {
        for (const auto& entry : engine_entries) {
            const bool is_selected = (entry.kind == ui.fft_engine);
            std::string item_label = entry.available
                ? std::string(entry.label)
                : (std::string(entry.label) + " (Unavailable)");
            const ImGuiSelectableFlags flags = entry.available ? 0 : ImGuiSelectableFlags_Disabled;
            if (ImGui::Selectable(item_label.c_str(), is_selected, flags)) {
                if (entry.available && entry.kind != ui.fft_engine) {
                    app_.reconfigure_fft_engine(entry.kind);
                }
            }
            if (!entry.available && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", entry.unavailable_reason);
            }
            if (is_selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    const std::string active_engine_dsp = app_.active_fft_engine_name();
    ImGui::TextDisabled("Active Engine: %s", active_engine_dsp.c_str());
    if (!avx2_ok) {
        ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.25f, 1.0f),
                           "AVX2: Unavailable (CPU/OS unsupported)");
    }

    const char* win_names[] = { "Rectangular", "Hann", "Hamming", "Blackman" };
    int win_idx = static_cast<int>(ui.window_type);
    if (ImGui::Combo("Window Function", &win_idx, win_names, IM_ARRAYSIZE(win_names))) {
        app_.reconfigure_dsp(ui.fft_size, static_cast<sdr::dsp::WindowType>(win_idx), ui.ema_alpha);
    }

    float ema_val = ui.ema_alpha;
    if (ImGui::SliderFloat("EMA Averaging", &ema_val, 0.01f, 1.0f, "%.2f")) {
        app_.reconfigure_dsp(ui.fft_size, ui.window_type, ema_val);
    }
}

void DesktopWindow::render_waterfall_controls_section() {
    auto& ui = app_.control_panels().state();

    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), "3. Waterfall Spectrogram Display");
    ImGui::Separator();

    const char* cm_names[] = { "Google Turbo", "Viridis", "Inferno", "Grayscale" };
    int cm_idx = static_cast<int>(ui.colormap);
    if (ImGui::Combo("Colormap", &cm_idx, cm_names, IM_ARRAYSIZE(cm_names))) {
        ui.colormap = static_cast<ColormapType>(cm_idx);
    }

    float min_db = ui.waterfall_min_db;
    float max_db = ui.waterfall_max_db;
    if (ImGui::DragFloatRange2("dBFS Range", &min_db, &max_db,
                               1.0f, -200.0f, 0.0f, "Min: %.0f dB", "Max: %.0f dB")) {
        std::string err;
        if (ControlPanels::validate_waterfall_range(min_db, max_db, err)) {
            ui.waterfall_min_db = min_db;
            ui.waterfall_max_db = max_db;
        } else {
            app_.report_error(err, ErrorSeverity::Warning);
        }
    }
}

void DesktopWindow::render_telemetry_section() {
    const auto& d = app_.telemetry().data();

    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), "4. Diagnostics & Telemetry");
    ImGui::Separator();
    const std::string active_engine = app_.active_fft_engine_name();
    ImGui::Text("Active FFT: %s", active_engine.c_str());
    ImGui::Text("DSP Frame Time: %u us", d.dsp_frame_time_us.load(std::memory_order_relaxed));
    ImGui::BulletText("Normalization: %u us", d.dsp_normalization_us.load(std::memory_order_relaxed));
    ImGui::BulletText("Windowing:     %u us", d.dsp_windowing_us.load(std::memory_order_relaxed));
    ImGui::BulletText("FFT Compute:   %u us", d.dsp_fft_time_us.load(std::memory_order_relaxed));
    ImGui::BulletText("PSD + EMA:     %u us", d.dsp_psd_ema_us.load(std::memory_order_relaxed));
    ImGui::Text("DSP Queue Fill:         %u", d.dsp_queue_fill.load(std::memory_order_relaxed));
    ImGui::Text("Dropped Blocks (DSP):   %llu", static_cast<unsigned long long>(d.blocks_dropped_dsp.load(std::memory_order_relaxed)));
    ImGui::Text("Skipped Frames (GUI):   %llu", static_cast<unsigned long long>(d.frames_skipped_gui.load(std::memory_order_relaxed)));
}

void DesktopWindow::render_visualization_panel() {
    const auto& ui = app_.control_panels().state();

    const auto& peak = app_.psd_plot().peak_info();
    ImGui::Text("Power Spectral Density (PSD) | Peak: %.3f MHz (%.1f dBFS/Hz) | Noise Floor: %.1f dBFS/Hz",
                peak.freq_mhz, peak.power_dbfs_hz, app_.psd_plot().noise_floor_estimate());

    const auto& freqs = app_.psd_plot().freq_axis_mhz();
    const auto& powers = app_.psd_plot().power_dbfs_hz();

    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float total_avail_h = ImGui::GetContentRegionAvail().y;
    const float psd_plot_h = std::max(220.0f, total_avail_h * 0.42f);

    constexpr float kColorbarWidth = 100.0f;
    const float item_spacing_x = ImGui::GetStyle().ItemSpacing.x;
    const float plot_w = std::max(200.0f, avail_w - kColorbarWidth - item_spacing_x);

    const double safe_fs_hz = (std::isfinite(ui.sample_rate_hz) && ui.sample_rate_hz > 0.0)
        ? ui.sample_rate_hz
        : 2'400'000.0;
    const auto [fallback_x_min_mhz, fallback_x_max_mhz] = waterfall_freq_bounds_mhz(ui.center_freq_hz, safe_fs_hz);
    const bool have_psd_bounds = !freqs.empty() && (app_.psd_plot().x_max_mhz() > app_.psd_plot().x_min_mhz());
    const double x_min_mhz = have_psd_bounds ? app_.psd_plot().x_min_mhz() : fallback_x_min_mhz;
    const double x_max_mhz = have_psd_bounds ? app_.psd_plot().x_max_mhz() : fallback_x_max_mhz;

    // Guard dBFS range so min < max (avoids ColormapScale zero-division).
    const double wf_min_db = static_cast<double>(ui.waterfall_min_db);
    const double wf_max_db = (ui.waterfall_max_db > ui.waterfall_min_db)
        ? static_cast<double>(ui.waterfall_max_db)
        : (wf_min_db + 1.0);

    const double raw_t_history = GlWaterfall::time_span_seconds(app_.waterfall().height(),
                                                              ui.fft_size,
                                                              ui.sample_rate_hz);
    const double t_history = (std::isfinite(raw_t_history) && raw_t_history > 0.0) ? raw_t_history : 1.0;

    const bool aligned = ImPlot::BeginAlignedPlots("##SdrAlignedPlots", true);

    if (ImPlot::BeginPlot("##PsdPlot", ImVec2(plot_w, psd_plot_h), ImPlotFlags_NoTitle)) {
        ImPlot::SetupAxes("Frequency [MHz]", "Power Density [dBFS/Hz]",
                          ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_Y1, wf_min_db, wf_max_db + 15.0, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_X1, x_min_mhz, x_max_mhz, ImPlotCond_Always);

        if (!freqs.empty() && freqs.size() == powers.size() && powers.size() > 1) {
            const double xstart = freqs.front();
            const double xscale = (freqs.back() - freqs.front()) / static_cast<double>(powers.size() - 1);

            ImPlot::SetNextLineStyle(ImVec4(0.4f, 0.7f, 1.0f, 1.0f), 1.5f);
            ImPlot::PlotLine("PSD", powers.data(), static_cast<int>(powers.size()), xscale, xstart);

            const auto& hold = app_.psd_plot().peak_hold_dbfs_hz();
            if (hold.size() == powers.size()) {
                ImPlot::SetNextLineStyle(ImVec4(1.0f, 0.4f, 0.3f, 0.6f), 1.0f);
                ImPlot::PlotLine("Peak Hold", hold.data(), static_cast<int>(hold.size()), xscale, xstart);
            }
        }
        ImPlot::EndPlot();
    }

    ImGui::Spacing();
    ImGui::Text("Waterfall Spectrogram (Top = Oldest: -%.2f s, Bottom = Newest: 0.0 s)", t_history);

    const float wf_avail_h = ImGui::GetContentRegionAvail().y - 6.0f;
    const float wf_h = std::max(180.0f, wf_avail_h);

    if (ImPlot::BeginPlot("##WaterfallPlot", ImVec2(plot_w, wf_h),
                          ImPlotFlags_NoTitle | ImPlotFlags_NoLegend)) {
        ImPlot::SetupAxes("Frequency [MHz]", "Time [s]",
                          ImPlotAxisFlags_None, ImPlotAxisFlags_Invert);
        ImPlot::SetupAxisLimits(ImAxis_X1, x_min_mhz, x_max_mhz, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -t_history, 0.0, ImPlotCond_Always);

        if (waterfall_texture_ != 0) {
            // With ImPlotAxisFlags_Invert on Y1:
            //   p1 = (x_min, 0.0)        = bottom-left -> uv0 (newest row: uv_offset + 1.0)
            //   p2 = (x_max, -t_history) = top-right   -> uv1 (oldest row: uv_offset)
            const float uv_offset = app_.waterfall().uv_v_offset();
            const ImVec2 uv0(0.0f, uv_offset + 1.0f);
            const ImVec2 uv1(1.0f, uv_offset);
            ImPlot::PlotImage("##WaterfallImage",
                              static_cast<ImTextureID>(waterfall_texture_),
                              ImPlotPoint(x_min_mhz, -t_history),
                              ImPlotPoint(x_max_mhz, 0.0),
                              uv0, uv1);
        }
        ImPlot::EndPlot();
    }

    if (aligned) {
        ImPlot::EndAlignedPlots();
    }

    ImGui::SameLine();
    const ImPlotColormap active_cmap = implot_colormap_for(ui.colormap);
    ImPlot::ColormapScale("Power [dBFS/Hz]",
                          wf_min_db, wf_max_db,
                          ImVec2(kColorbarWidth, wf_h),
                          "%.0f",
                          ImPlotColormapScaleFlags_None,
                          active_cmap);
}

void DesktopWindow::render_imgui_frame() {
    app_.poll_async_errors();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(io.DisplaySize, ImGuiCond_Always);

    ImGui::Begin("SDR Desktop Control & Visualization", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_MenuBar);

    render_menu_bar();
    render_error_banner();

    ImGui::BeginChild("LeftControlPanel", ImVec2(370.0f, 0.0f), ImGuiChildFlags_Border);
    render_source_section();
    render_file_player_section();
    render_tuning_and_dsp_section();
    render_waterfall_controls_section();
    render_telemetry_section();
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("RightVisPanel", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    render_visualization_panel();
    ImGui::EndChild();

    ImGui::End();

    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void DesktopWindow::run() {
    if (!window_) {
        return;
    }

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();

        if (app_.render_step()) {
            update_opengl_texture();
        }

        int display_w, display_h;
        glfwGetFramebufferSize(window_, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        glClearColor(0.08f, 0.09f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        render_imgui_frame();

        glfwSwapBuffers(window_);
    }
}

int sdr_viewer_main(int argc, char* argv[]) {
    SignalHandlerGuard sig_guard(viewer_signal_handler);

    AppConfig config;
    bool headless_mode = false;
    uint32_t demo_duration_sec = 3;
    SourceSelection source_type = SourceSelection::SyntheticTone;
    std::string file_path;
    std::string export_waterfall_path;
    ColormapType colormap_type = ColormapType::Turbo;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = (argv && argv[i]) ? argv[i] : "";
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: sdr_viewer [options]\n\n"
                      << "Real-Time C++20 SDR Signal Acquisition, DSP & Visualization\n\n"
                      << "Options:\n"
                      << "  --demo, --headless     Run automated streaming demonstration\n"
                      << "  --duration <sec>       Duration in seconds for demo mode (default: 3s)\n"
                      << "  --source <type>        Source type: tone (default), dualtone, noise, file, rtlsdr\n"
                      << "  --file <path>          I/Q binary file path for file source\n"
                      << "  --rate <sps>           Sample rate in Hz (default: 2,400,000)\n"
                      << "  --freq <hz>            Center frequency in Hz (default: 100,000,000)\n"
                      << "  --fft <size>           FFT transform size: 1024, 2048, 4096, 8192, 16384\n"
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
                      << "  --fft-engine <type>    FFT engine: basic, planned, avx2, fftw (default: fftw)\n"
#else
                      << "  --fft-engine <type>    FFT engine: basic, planned, avx2 (default: planned; fftw disabled)\n"
#endif
                      << "  --colormap <type>      Colormap: turbo (default), viridis, inferno, grayscale\n"
                      << "  --export-waterfall <f> Export spectrogram to BMP or PPM image file upon exit\n"
                      << "  --help, -h             Print this help message\n";
            return 0;
        } else if (arg == "--demo" || arg == "--headless") {
            headless_mode = true;
        } else if (arg == "--duration") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --duration requires a non-negative integer value.\n";
                return 1;
            }
            const std::string_view raw_val = argv[++i] ? argv[i] : "";
            unsigned long val = 0;
            if (!parse_unsigned_long_arg(raw_val, val) ||
                val > static_cast<unsigned long>(std::numeric_limits<uint32_t>::max())) {
                std::cerr << "[Error] Invalid --duration value: '" << raw_val
                          << "' (expected non-negative integer <= "
                          << std::numeric_limits<uint32_t>::max() << ").\n";
                return 1;
            }
            demo_duration_sec = static_cast<uint32_t>(val);
        } else if (arg == "--source") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --source requires a value (tone, dualtone, noise, file, or rtlsdr).\n";
                return 1;
            }
            const std::string st = argv[++i] ? argv[i] : "";
            if (st == "tone") {
                source_type = SourceSelection::SyntheticTone;
            } else if (st == "dualtone") {
                source_type = SourceSelection::SyntheticDualTone;
            } else if (st == "noise") {
                source_type = SourceSelection::SyntheticNoise;
            } else if (st == "file") {
                source_type = SourceSelection::FileReplay;
            } else if (st == "rtlsdr") {
                source_type = SourceSelection::RtlSdrHardware;
            } else {
                std::cerr << "[Error] Invalid --source value: '" << st
                          << "' (expected tone, dualtone, noise, file, or rtlsdr).\n";
                return 1;
            }
        } else if (arg == "--file") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --file requires a path.\n";
                return 1;
            }
            file_path = argv[++i] ? argv[i] : "";
            source_type = SourceSelection::FileReplay;
        } else if (arg == "--rate") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --rate requires a numeric sample rate in Hz.\n";
                return 1;
            }
            const std::string_view raw_val = argv[++i] ? argv[i] : "";
            double rate_val = 0.0;
            if (!parse_double_arg(raw_val, rate_val)) {
                std::cerr << "[Error] Invalid --rate value: '" << raw_val << "'.\n";
                return 1;
            }
            config.sample_rate = rate_val;
        } else if (arg == "--freq") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --freq requires a numeric center frequency in Hz.\n";
                return 1;
            }
            const std::string_view raw_val = argv[++i] ? argv[i] : "";
            double freq_val = 0.0;
            if (!parse_double_arg(raw_val, freq_val)) {
                std::cerr << "[Error] Invalid --freq value: '" << raw_val << "'.\n";
                return 1;
            }
            config.center_freq = freq_val;
        } else if (arg == "--fft") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --fft requires a positive integer size.\n";
                return 1;
            }
            const std::string_view raw_val = argv[++i] ? argv[i] : "";
            unsigned long fft_val = 0;
            if (!parse_unsigned_long_arg(raw_val, fft_val) ||
                fft_val == 0 ||
                fft_val > static_cast<unsigned long>(std::numeric_limits<size_t>::max())) {
                std::cerr << "[Error] Invalid --fft value: '" << raw_val
                          << "' (expected positive integer).\n";
                return 1;
            }
            config.fft_size = static_cast<size_t>(fft_val);
        } else if (arg == "--fft-engine" || arg.rfind("--fft-engine=", 0) == 0) {
            std::string engine_str;
            if (arg == "--fft-engine") {
                if (i + 1 >= argc) {
                    std::cerr << "[Error] --fft-engine requires a value (basic, planned, avx2, or fftw).\n";
                    return 1;
                }
                engine_str = argv[++i] ? argv[i] : "";
            } else {
                engine_str = arg.substr(std::string_view("--fft-engine=").size());
                if (engine_str.empty()) {
                    std::cerr << "[Error] --fft-engine= requires a non-empty value (basic, planned, avx2, or fftw).\n";
                    return 1;
                }
            }
            try {
                config.fft_engine = sdr::dsp::parse_fft_engine_kind(engine_str);
            } catch (const std::invalid_argument& e) {
                std::cerr << "[Error] " << e.what() << "\n";
                return 1;
            }
#if !(defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW)
            if (config.fft_engine == sdr::dsp::FftEngineKind::Fftw) {
                std::cerr << "[Error] FFT engine 'fftw' is unavailable because this build was configured with "
                          << "-DENABLE_FFTW=OFF. Use --fft-engine basic, planned, or avx2.\n";
                return 1;
            }
#endif
            if (config.fft_engine == sdr::dsp::FftEngineKind::Avx2 &&
                !sdr::dsp::is_avx2_supported()) {
                const auto info = sdr::dsp::query_avx2_support();
                std::cerr << "[Error] FFT engine 'avx2' is unavailable on this host "
                          << "(CPUID AVX=" << (info.cpuid_avx ? 1 : 0)
                          << ", AVX2=" << (info.cpuid_avx2 ? 1 : 0)
                          << ", FMA=" << (info.cpuid_fma ? 1 : 0)
                          << ", OSXSAVE=" << (info.cpuid_osxsave ? 1 : 0)
                          << ", XGETBV_YMM=" << (info.xgetbv_xmm_ymm ? 1 : 0)
                          << "). Use --fft-engine basic, planned"
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
                          << ", or fftw.\n";
#else
                          << ".\n";
#endif
                return 1;
            }
        } else if (arg == "--export-waterfall") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --export-waterfall requires an output file path.\n";
                return 1;
            }
            export_waterfall_path = argv[++i] ? argv[i] : "";
        } else if (arg == "--colormap") {
            if (i + 1 >= argc) {
                std::cerr << "[Error] --colormap requires a value (turbo, viridis, inferno, or grayscale).\n";
                return 1;
            }
            const std::string cm = argv[++i] ? argv[i] : "";
            if (cm == "turbo") {
                colormap_type = ColormapType::Turbo;
            } else if (cm == "viridis") {
                colormap_type = ColormapType::Viridis;
            } else if (cm == "inferno") {
                colormap_type = ColormapType::Inferno;
            } else if (cm == "gray" || cm == "grayscale") {
                colormap_type = ColormapType::Grayscale;
            } else {
                std::cerr << "[Error] Invalid --colormap value: '" << cm
                          << "' (expected turbo, viridis, inferno, or grayscale).\n";
                return 1;
            }
        } else {
            std::cerr << "[Error] Unknown option '" << arg << "'. Use --help for usage.\n";
            return 1;
        }
    }

    if (!std::isfinite(config.sample_rate) || config.sample_rate <= 0.0) {
        std::cerr << "[Error] Invalid --rate: sample rate must be finite and > 0 Hz.\n";
        return 1;
    }
    if (!std::isfinite(config.center_freq) || config.center_freq < 0.0) {
        std::cerr << "[Error] Invalid --freq: center frequency must be finite and >= 0 Hz.\n";
        return 1;
    }
    std::string dsp_err;
    if (!ControlPanels::validate_dsp_params(config.fft_size, config.ema_alpha, config.fft_engine, dsp_err)) {
        std::cerr << "[Error] Invalid --fft: " << dsp_err << "\n";
        return 1;
    }

    std::cout << "========================================================================\n";
    std::cout << "  C++20 SDR Signal Acquisition, DSP & Visualization Desktop Application  \n";
    std::cout << "========================================================================\n";
    std::cout << " Mode: " << (headless_mode ? "Headless Demo" : "Interactive Live Stream") << "\n";
    std::cout << " Sample Rate: " << (config.sample_rate / 1e6) << " Msps | Center Freq: "
              << (config.center_freq / 1e6) << " MHz | FFT Size: " << config.fft_size
              << " | FFT Engine: " << sdr::dsp::to_string(config.fft_engine) << "\n";
    std::cout << "------------------------------------------------------------------------\n";

    try {
        SdrApp app(config);
        if (const auto init_err = app.error_status(); init_err.has_error()) {
            std::cerr << ControlPanels::format_error_status(init_err) << "\n";
        }
        std::cout << "[Info] Active FFT Engine: " << app.active_fft_engine_name() << "\n";
        app.control_panels().state().colormap = colormap_type;

        bool startup_ok = true;
        if (!app.switch_source(source_type, file_path)) {
            const auto err = app.error_status();
            std::cerr << "[Error] "
                      << (err.has_error() ? err.message : "Failed to initialize selected data source.")
                      << "\n";
            startup_ok = false;
        }

        const auto wav_hdr = app.current_wav_header();
        if (wav_hdr.is_wav) {
            std::cout << " [WAV Header] Format: " << (wav_hdr.audio_format == 3 ? "IEEE Float" : "PCM")
                      << " " << wav_hdr.bits_per_sample << "-bit, Channels: " << wav_hdr.num_channels
                      << " | Sample Rate: " << (wav_hdr.sample_rate / 1e6) << " Msps"
                      << " | Center Freq: " << (app.control_panels().state().center_freq_hz / 1e6) << " MHz"
                      << " | Data Size: " << (wav_hdr.data_size / (1024 * 1024)) << " MB\n";
        }

        if (startup_ok && !app.start()) {
            const auto err = app.error_status();
            std::cerr << "[Error] "
                      << (err.has_error() ? err.message : "Failed to start acquisition and processing pipeline.")
                      << "\n";
            startup_ok = false;
        }

        if (startup_ok) {
            std::cout << "[Info] Acquisition and DSP Pipeline successfully running.\n";
        }

        if (headless_mode) {
            if (!startup_ok) {
                return 1;
            }
            std::cout << "[Info] Running demonstration for " << demo_duration_sec << " seconds...\n";
            const auto start_tp = std::chrono::steady_clock::now();
            uint32_t last_sec = 0;

            while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
                app.render_step();

                const auto elapsed_count = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - start_tp).count();
                const uint32_t elapsed_sec = (elapsed_count > 0) ? static_cast<uint32_t>(elapsed_count) : 0U;

                if (elapsed_sec > last_sec) {
                    last_sec = elapsed_sec;
                    std::cout << "\n" << app.control_panels().format_status_summary(app.telemetry()) << std::endl;
                }

                if (elapsed_sec >= demo_duration_sec) {
                    break;
                }

                std::this_thread::sleep_for(std::chrono::milliseconds(16));
            }
        } else {
            std::cout << "[Info] Initializing desktop GUI window (GLFW / Dear ImGui / ImPlot)...\n";
            DesktopWindow desktop(app);
            if (desktop.init(1400, 900, "SDR Signal Processing & Visualization (C++20)")) {
                std::cout << "[Info] Desktop GUI window opened successfully. Close window or press Ctrl+C to terminate.\n";
                desktop.run();
            } else {
                if (!startup_ok) {
                    std::cerr << "[Error] Graphical display unavailable and source/pipeline startup failed.\n";
                    return 1;
                }
                std::cout << "[Notice] Graphical display unavailable (no Wayland/X11). Falling back to headless streaming. Press Ctrl+C to stop.\n";
                while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
                    app.render_step();
                    std::this_thread::sleep_for(std::chrono::milliseconds(16));
                }
            }
        }

        if (!export_waterfall_path.empty()) {
            std::cout << "\n[Info] Exporting waterfall spectrogram to: " << export_waterfall_path << "...\n";
            bool ok = false;
            if (export_waterfall_path.ends_with(".ppm")) {
                ok = app.waterfall().export_ppm(export_waterfall_path);
            } else {
                ok = app.waterfall().export_bmp(export_waterfall_path);
            }
            if (ok) {
                std::cout << "[Success] Spectrogram image saved successfully ("
                          << app.waterfall().width() << "x" << app.waterfall().height() << " px).\n";
            } else {
                std::cerr << "[Error] Failed to write spectrogram image to: " << export_waterfall_path << "\n";
            }
        }

        std::cout << "\n[Info] Clean shutdown signal received. Terminating pipelines...\n";
        app.stop();
        std::cout << "[Info] Application shut down cleanly.\n";
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }

    return 0;
}

} // namespace sdr::gui
