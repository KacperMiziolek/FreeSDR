#include "sdr/dsp/avx2_fft.hpp"
#include "sdr/dsp/basic_fft.hpp"
#include "sdr/dsp/planned_scalar_fft.hpp"
#include "sdr/telemetry/stage_timer.hpp"

#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
#include "sdr/dsp/fftw_engine.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t kMaxSupportedFftSize = 65536;
constexpr size_t kDefaultTimedSamples = 200;
constexpr double kParityRelL2Threshold = 1e-4;

struct CliOptions {
    std::string profile;
    bool profile_explicit{false};
    std::optional<std::filesystem::path> csv_path;
    std::vector<size_t> sizes{256, 1024, 4096, 16384, 65536};
    size_t timed_samples{kDefaultTimedSamples};
    std::optional<size_t> warmup_override;
    std::optional<size_t> batch_override;
    bool simulate_no_avx2{false};
};

struct BenchmarkRow {
    std::string profile;
    std::string engine_id;
    std::string engine_name;
    size_t fft_size{0};
    double plan_time_us{0.0};
    std::string aux_memory_bytes;
    size_t warmup_calls{0};
    size_t batch_size{1};
    size_t timed_samples{0};
    size_t total_timed_calls{0};
    double min_us{0.0};
    double q1_us{0.0};
    double median_us{0.0};
    double q3_us{0.0};
    double iqr_us{0.0};
    double p95_us{0.0};
    double mean_us{0.0};
    double stddev_us{0.0};
    double max_us{0.0};
    double throughput_msps{0.0};
    double est_gflops{0.0};
    double speedup_vs_basic{0.0};
    double speedup_vs_planned{0.0};
    double speedup_basic_over_planned{0.0};
    int avx2_supported{0};
    int fftw_enabled{0};
};

inline void do_not_optimize_output(const std::complex<float>* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(ptr) : "memory");
#else
    volatile const std::complex<float>* sink = ptr;
    (void)sink;
#endif
}

[[nodiscard]] size_t default_batch_size_for_n(size_t n) noexcept {
    if (n <= 256) {
        return 500;
    }
    if (n <= 512) {
        return 250;
    }
    if (n <= 1024) {
        return 100;
    }
    if (n <= 2048) {
        return 50;
    }
    if (n <= 4096) {
        return 25;
    }
    if (n <= 8192) {
        return 10;
    }
    if (n <= 16384) {
        return 5;
    }
    return 1;
}

[[nodiscard]] std::string infer_profile_from_argv0(const char* argv0) {
    if (argv0 == nullptr) {
        return "unspecified";
    }
    const std::string base = std::filesystem::path(argv0).filename().string();
    if (base.find("scalar") != std::string::npos) {
        return "scalar";
    }
    if (base.find("auto") != std::string::npos) {
        return "compiler-auto";
    }
    return "unspecified";
}

[[nodiscard]] std::optional<size_t> parse_unsigned_arg(std::string_view val, bool allow_zero) {
    if (val.empty() || val[0] == '-') {
        return std::nullopt;
    }
    try {
        std::string s(val);
        size_t pos = 0;
        const unsigned long long parsed = std::stoull(s, &pos, 10);
        if (pos != s.size()) {
            return std::nullopt;
        }
        if (!allow_zero && parsed == 0ULL) {
            return std::nullopt;
        }
        if (parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
            return std::nullopt;
        }
        return static_cast<size_t>(parsed);
    } catch (...) {
        return std::nullopt;
    }
}

void print_usage(const char* argv0) {
    const std::string bin_name = (argv0 != nullptr)
        ? std::filesystem::path(argv0).filename().string()
        : std::string("sdr_fft_benchmark");
    std::cout
        << "Usage: " << bin_name << " [options]\n"
        << "Options:\n"
        << "  --profile <scalar|compiler-auto>  Profile label for output/metadata "
           "(default: inferred from binary name)\n"
        << "  --csv <path>                      Write pure RFC-4180 CSV to <path> and companion <stem>.meta.json\n"
        << "  --size <N>                        Run single power-of-two FFT size in [1, 65536]\n"
        << "                                    (default sweep: 256, 1024, 4096, 16384, 65536)\n"
        << "  --iterations <M>                  Number of timed batch samples per engine/size (default: 200)\n"
        << "  --warmup <W>                      Override warmup calls per engine/size\n"
        << "                                    (default: max(100, 4 * batch_size))\n"
        << "  --batch <B|auto>                  Override calls per timed batch (default: deterministic per-N schedule)\n"
        << "  --simulate-no-avx2                Simulate missing CPU/OS AVX2+FMA support via ScopedAvx2SupportOverride\n"
        << "  --help, -h                        Display this help message and exit 0\n";
}

[[nodiscard]] std::vector<std::complex<float>> generate_test_signal(size_t n) {
    std::vector<std::complex<float>> signal(n);
    constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
    constexpr double kFreq1 = 0.125;    // bin-aligned N/8 for N >= 8
    constexpr double kFreq2 = 0.314159; // off-bin tone

    uint32_t rng = 0x5EED2026U;
    auto next_unit_noise = [&rng]() noexcept -> float {
        rng = rng * 1664525U + 1013904223U;
        const uint32_t top24 = (rng >> 8U);
        const float u = static_cast<float>(top24) / static_cast<float>(1U << 24U);
        return (u * 2.0f - 1.0f) * 0.1f; // bounded in [-0.1, +0.1]
    };

    for (size_t idx = 0; idx < n; ++idx) {
        const double phase1 = kTwoPi * kFreq1 * static_cast<double>(idx);
        const double phase2 = kTwoPi * kFreq2 * static_cast<double>(idx);
        const float re = 0.7f * static_cast<float>(std::cos(phase1))
                       + 0.3f * static_cast<float>(std::cos(phase2))
                       + next_unit_noise();
        const float im = 0.7f * static_cast<float>(std::sin(phase1))
                       + 0.3f * static_cast<float>(std::sin(phase2))
                       + next_unit_noise();
        signal[idx] = std::complex<float>(re, im);
    }
    return signal;
}

[[nodiscard]] double r7_quantile(const std::vector<double>& sorted, double p) noexcept {
    const size_t m = sorted.size();
    if (m == 0) {
        return 0.0;
    }
    if (m == 1) {
        return sorted.front();
    }
    const double pos = p * static_cast<double>(m - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, m - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

void verify_finite_and_sink(const std::vector<std::complex<float>>& out, size_t n) {
    if (n == 0) {
        return;
    }
    volatile float sink = out[0].real() + out[n / 2].imag() + out[n - 1].real();
    (void)sink;

    for (size_t k = 0; k < n; ++k) {
        if (!std::isfinite(out[k].real()) || !std::isfinite(out[k].imag())) {
            throw std::runtime_error("Non-finite FFT output detected at bin " + std::to_string(k));
        }
    }
}

[[nodiscard]] double compute_relative_l2_diff(
    const std::vector<std::complex<float>>& test_out,
    const std::vector<std::complex<float>>& ref_out) noexcept
{
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t k = 0; k < ref_out.size(); ++k) {
        const double dr = static_cast<double>(test_out[k].real()) - static_cast<double>(ref_out[k].real());
        const double di = static_cast<double>(test_out[k].imag()) - static_cast<double>(ref_out[k].imag());
        const double rr = static_cast<double>(ref_out[k].real());
        const double ri = static_cast<double>(ref_out[k].imag());
        diff_sq += dr * dr + di * di;
        ref_sq += rr * rr + ri * ri;
    }
    const double denom = std::max(1e-12, std::sqrt(ref_sq));
    return std::sqrt(diff_sq) / denom;
}

template <typename EngineType>
BenchmarkRow benchmark_engine(
    const std::string& profile,
    const std::string& engine_id,
    bool opaque_aux_memory,
    bool avx2_supported_flag,
    size_t n,
    const std::vector<std::complex<float>>& in,
    std::vector<std::complex<float>>& out,
    const CliOptions& opts)
{
    BenchmarkRow row;
    row.profile = profile;
    row.engine_id = engine_id;
    row.fft_size = n;
    row.avx2_supported = avx2_supported_flag ? 1 : 0;
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
    row.fftw_enabled = 1;
#else
    row.fftw_enabled = 0;
#endif

    // Pass 0 explicitly because FftwEngine defaults initial_fft_size to 4096.
    EngineType engine(0);
    sdr::telemetry::StageTimer plan_timer;
    engine.init(n);
    row.plan_time_us = static_cast<double>(plan_timer.elapsed_ns()) / 1000.0;
    row.engine_name = engine.name();
    row.aux_memory_bytes = opaque_aux_memory
        ? std::string("NA")
        : std::to_string(engine.auxiliary_memory_bytes());

    row.batch_size = opts.batch_override.value_or(default_batch_size_for_n(n));
    row.warmup_calls = opts.warmup_override.value_or(std::max<size_t>(100, 4 * row.batch_size));
    row.timed_samples = opts.timed_samples;
    row.total_timed_calls = row.batch_size * row.timed_samples;

    for (size_t w = 0; w < row.warmup_calls; ++w) {
        engine.execute(in.data(), out.data());
        do_not_optimize_output(out.data());
    }

    std::vector<double> samples_us;
    samples_us.reserve(row.timed_samples);
    for (size_t sample_idx = 0; sample_idx < row.timed_samples; ++sample_idx) {
        sdr::telemetry::StageTimer sample_timer;
        for (size_t batch_idx = 0; batch_idx < row.batch_size; ++batch_idx) {
            engine.execute(in.data(), out.data());
            do_not_optimize_output(out.data());
        }
        const double elapsed_ns = static_cast<double>(sample_timer.elapsed_ns());
        samples_us.push_back((elapsed_ns / 1000.0) / static_cast<double>(row.batch_size));
    }

    verify_finite_and_sink(out, n);

    std::sort(samples_us.begin(), samples_us.end());
    row.min_us = samples_us.front();
    row.max_us = samples_us.back();
    row.q1_us = r7_quantile(samples_us, 0.25);
    row.median_us = r7_quantile(samples_us, 0.50);
    row.q3_us = r7_quantile(samples_us, 0.75);
    row.iqr_us = row.q3_us - row.q1_us;
    row.p95_us = r7_quantile(samples_us, 0.95);

    const double sum_us = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    row.mean_us = sum_us / static_cast<double>(samples_us.size());
    if (samples_us.size() > 1) {
        double sq_diff_sum = 0.0;
        for (const double sample_val : samples_us) {
            const double delta = sample_val - row.mean_us;
            sq_diff_sum += delta * delta;
        }
        row.stddev_us = std::sqrt(sq_diff_sum / static_cast<double>(samples_us.size() - 1));
    } else {
        row.stddev_us = 0.0;
    }

    row.throughput_msps = (row.median_us > 0.0)
        ? (static_cast<double>(n) / row.median_us)
        : 0.0;
    if (n > 1 && row.median_us > 0.0) {
        const double flops = 5.0 * static_cast<double>(n) * std::log2(static_cast<double>(n));
        row.est_gflops = flops / (row.median_us * 1000.0);
    } else {
        row.est_gflops = 0.0;
    }

    return row;
}

[[nodiscard]] std::string csv_escape(std::string_view field) {
    bool needs_quotes = false;
    for (const char ch : field) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) {
        return std::string(field);
    }
    std::string out;
    out.reserve(field.size() + 2);
    out.push_back('"');
    for (const char ch : field) {
        if (ch == '"') {
            out.push_back('"');
        }
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: {
                const auto uc = static_cast<unsigned char>(ch);
                if (uc < 0x20U) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned int>(uc);
                    out += oss.str();
                } else {
                    out.push_back(ch);
                }
                break;
            }
        }
    }
    return out;
}

[[nodiscard]] std::string current_utc_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
#if defined(__linux__) || defined(__unix__)
    gmtime_r(&now, &tm_utc);
#else
    if (const std::tm* tmp = std::gmtime(&now)) {
        tm_utc = *tmp;
    }
#endif
    char buf[32]{};
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc) == 0) {
        return "unknown";
    }
    return std::string(buf);
}

[[nodiscard]] std::string read_cpu_model_name() {
    std::ifstream ifs("/proc/cpuinfo");
    if (!ifs.is_open()) {
        return "unknown";
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("model name", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string val = line.substr(colon + 1);
                const size_t first = val.find_first_not_of(" \t");
                return (first != std::string::npos) ? val.substr(first) : std::string("unknown");
            }
        }
    }
    return "unknown";
}

[[nodiscard]] long read_logical_cpus() noexcept {
#if defined(__linux__) || defined(__unix__)
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? n : 0;
#else
    return 0;
#endif
}

[[nodiscard]] std::string compiler_description() {
#if defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#else
    return "unknown";
#endif
}

[[nodiscard]] std::string compile_time_isa_macros() {
    std::vector<std::string> macros;
#if defined(__SSE2__)
    macros.emplace_back("__SSE2__");
#endif
#if defined(__AVX__)
    macros.emplace_back("__AVX__");
#endif
#if defined(__AVX2__)
    macros.emplace_back("__AVX2__");
#endif
#if defined(__FMA__)
    macros.emplace_back("__FMA__");
#endif
#if defined(__AVX512F__)
    macros.emplace_back("__AVX512F__");
#endif
    if (macros.empty()) {
        return "none";
    }
    std::string joined;
    for (size_t idx = 0; idx < macros.size(); ++idx) {
        if (idx > 0) {
            joined += ", ";
        }
        joined += macros[idx];
    }
    return joined;
}

[[nodiscard]] std::filesystem::path companion_meta_path(const std::filesystem::path& csv_path) {
    if (csv_path.extension() == ".csv") {
        return csv_path.parent_path() / (csv_path.stem().string() + ".meta.json");
    }
    return std::filesystem::path(csv_path.string() + ".meta.json");
}

void write_csv_file(const std::filesystem::path& path, const std::vector<BenchmarkRow>& rows) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open CSV output file: " + path.string());
    }

    ofs << "profile,engine_id,engine_name,fft_size,plan_time_us,aux_memory_bytes,"
           "warmup_calls,batch_size,timed_samples,total_timed_calls,"
           "min_us,q1_us,median_us,q3_us,iqr_us,p95_us,mean_us,stddev_us,max_us,"
           "throughput_msps,est_gflops,speedup_vs_basic,speedup_vs_planned,"
           "speedup_basic_over_planned,avx2_supported,fftw_enabled\n";

    for (const auto& r : rows) {
        ofs << csv_escape(r.profile) << ','
            << csv_escape(r.engine_id) << ','
            << csv_escape(r.engine_name) << ','
            << r.fft_size << ','
            << std::fixed << std::setprecision(3) << r.plan_time_us << ','
            << csv_escape(r.aux_memory_bytes) << ','
            << r.warmup_calls << ','
            << r.batch_size << ','
            << r.timed_samples << ','
            << r.total_timed_calls << ','
            << std::setprecision(4) << r.min_us << ','
            << r.q1_us << ','
            << r.median_us << ','
            << r.q3_us << ','
            << r.iqr_us << ','
            << r.p95_us << ','
            << r.mean_us << ','
            << r.stddev_us << ','
            << r.max_us << ','
            << std::setprecision(3) << r.throughput_msps << ','
            << std::setprecision(4) << r.est_gflops << ','
            << r.speedup_vs_basic << ','
            << r.speedup_vs_planned << ','
            << r.speedup_basic_over_planned << ','
            << r.avx2_supported << ','
            << r.fftw_enabled << '\n';
    }
    if (!ofs.good()) {
        throw std::runtime_error("I/O error while writing CSV file: " + path.string());
    }
}

void write_meta_json_file(
    const std::filesystem::path& meta_path,
    const std::string& binary_path,
    const std::string& profile,
    const CliOptions& opts,
    const sdr::dsp::Avx2SupportInfo& avx2_info)
{
    if (meta_path.has_parent_path()) {
        std::filesystem::create_directories(meta_path.parent_path());
    }
    std::ofstream ofs(meta_path, std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open metadata JSON file: " + meta_path.string());
    }

    std::string os_sysname = "unknown";
    std::string os_release = "unknown";
    std::string os_machine = "unknown";
#if defined(__linux__) || defined(__unix__)
    struct utsname uts{};
    if (uname(&uts) == 0) {
        os_sysname = uts.sysname;
        os_release = uts.release;
        os_machine = uts.machine;
    }
#endif

#if defined(__OPTIMIZE__)
    constexpr bool kOptimizeEnabled = true;
#else
    constexpr bool kOptimizeEnabled = false;
#endif
#if defined(__FAST_MATH__)
    constexpr bool kFastMathEnabled = true;
#else
    constexpr bool kFastMathEnabled = false;
#endif
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
    constexpr bool kFftwEnabled = true;
#else
    constexpr bool kFftwEnabled = false;
#endif

    const std::string kernel_vec_flags = (profile == "scalar")
        ? "-fno-tree-loop-vectorize -fno-tree-slp-vectorize (GCC) / -fno-vectorize -fno-slp-vectorize (Clang)"
        : "auto-vectorization enabled at baseline target ISA (-O3, no -march=native, no -ffast-math)";
    const bool avx2_ok = avx2_info.is_supported();

    ofs << "{\n"
        << "  \"schema_version\": \"1.1\",\n"
        << "  \"timestamp_utc\": \"" << json_escape(current_utc_iso8601()) << "\",\n"
        << "  \"profile\": \"" << json_escape(profile) << "\",\n"
        << "  \"binary\": \"" << json_escape(binary_path) << "\",\n"
        << "  \"data_type\": \"std::complex<float>\",\n"
        << "  \"fft_contract\": \"1D forward unnormalized DFT, natural order k=0..N-1, out-of-place\",\n"
        << "  \"sizes\": [";
    for (size_t idx = 0; idx < opts.sizes.size(); ++idx) {
        if (idx > 0) {
            ofs << ", ";
        }
        ofs << opts.sizes[idx];
    }
    ofs << "],\n"
        << "  \"timed_samples\": " << opts.timed_samples << ",\n"
        << "  \"warmup_rule\": \""
        << (opts.warmup_override.has_value()
                ? ("explicit(" + std::to_string(*opts.warmup_override) + ")")
                : std::string("max(100, 4 * batch_size)"))
        << "\",\n"
        << "  \"batch_rule\": \""
        << (opts.batch_override.has_value()
                ? ("explicit(" + std::to_string(*opts.batch_override) + ")")
                : std::string("deterministic_map({256:500, 1024:100, 4096:25, 16384:5, 65536:1})"))
        << "\",\n"
        << "  \"quantile_method\": \"R-7 linear interpolation\",\n"
        << "  \"dce_barrier\": \"asm volatile(\\\"\\\" : : \\\"r,m\\\"(out.data()) : \\\"memory\\\") + post-loop std::isfinite + BasicFft parity\",\n"
        << "  \"avx2_supported\": " << (avx2_ok ? "true" : "false") << ",\n"
        << "  \"avx2_simulated_unavailable\": " << (opts.simulate_no_avx2 ? "true" : "false") << ",\n"
        << "  \"avx2_support\": {\n"
        << "    \"cpuid_avx\": " << (avx2_info.cpuid_avx ? "true" : "false") << ",\n"
        << "    \"cpuid_avx2\": " << (avx2_info.cpuid_avx2 ? "true" : "false") << ",\n"
        << "    \"cpuid_fma\": " << (avx2_info.cpuid_fma ? "true" : "false") << ",\n"
        << "    \"cpuid_osxsave\": " << (avx2_info.cpuid_osxsave ? "true" : "false") << ",\n"
        << "    \"xgetbv_xmm_ymm\": " << (avx2_info.xgetbv_xmm_ymm ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"avx2_kernel_isa_flags\": \"-mavx2 -mfma (PRIVATE to sdr_fft_kernels_avx2 / src/dsp/avx2_fft_kernel.cpp only)\",\n"
        << "  \"fftw_enabled\": " << (kFftwEnabled ? "true" : "false") << ",\n"
        << "  \"fftw_mode_caveat\": \"Single-threaded FFTW_ESTIMATE; libfftw3f.so.3 uses runtime CPUID-dispatched SIMD (SSE2/AVX/AVX2/FMA) codelets independent of custom kernel profile; auxiliary_memory_bytes reported as NA because fftwf_plan heap usage is opaque.\",\n"
        << "  \"environment\": {\n"
        << "    \"os_sysname\": \"" << json_escape(os_sysname) << "\",\n"
        << "    \"os_release\": \"" << json_escape(os_release) << "\",\n"
        << "    \"os_machine\": \"" << json_escape(os_machine) << "\",\n"
        << "    \"cpu_model\": \"" << json_escape(read_cpu_model_name()) << "\",\n"
        << "    \"logical_cpus\": " << read_logical_cpus() << ",\n"
        << "    \"compiler\": \"" << json_escape(compiler_description()) << "\",\n"
        << "    \"cxx_standard\": " << static_cast<long>(__cplusplus) << ",\n"
        << "    \"optimize_enabled\": " << (kOptimizeEnabled ? "true" : "false") << ",\n"
        << "    \"fast_math_enabled\": " << (kFastMathEnabled ? "true" : "false") << ",\n"
        << "    \"compile_time_isa_macros\": \"" << json_escape(compile_time_isa_macros()) << " (baseline harness & non-AVX2 TUs)\",\n"
        << "    \"custom_kernel_vectorization_flags\": \"" << json_escape(kernel_vec_flags) << "\"\n"
        << "  }\n"
        << "}\n";

    if (!ofs.good()) {
        throw std::runtime_error("I/O error while writing metadata JSON file: " + meta_path.string());
    }
}

void print_banner(
    const std::string& profile,
    const CliOptions& opts,
    const sdr::dsp::Avx2SupportInfo& avx2_info)
{
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
    constexpr const char* kFftwStatus = "ON (single-threaded FFTW_ESTIMATE; runtime AVX2 SIMD caveat)";
#else
    constexpr const char* kFftwStatus = "OFF (custom C++20 engines only)";
#endif

    const bool avx2_ok = avx2_info.is_supported();

    std::cout << "======================================================================================================================================================\n"
              << " Real-Time SDR Custom C++20 FFT Benchmark (BasicFft vs PlannedScalarFft vs Avx2Fft"
#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
              << " vs FftwEngine"
#endif
              << ")\n"
              << "======================================================================================================================================================\n"
              << " Profile    : " << profile << "\n"
              << " Compiler   : " << compiler_description() << " | C++20 (" << __cplusplus << ") | Baseline ISA macros: "
              << compile_time_isa_macros() << "\n"
              << " CPU        : " << read_cpu_model_name() << " (" << read_logical_cpus() << " logical CPUs)\n"
              << " AVX2+FMA   : " << (avx2_ok ? "SUPPORTED" : "UNAVAILABLE (Avx2Fft skipped gracefully)")
              << (opts.simulate_no_avx2 ? " [simulated via --simulate-no-avx2]" : "")
              << " (avx=" << (avx2_info.cpuid_avx ? 1 : 0)
              << ", avx2=" << (avx2_info.cpuid_avx2 ? 1 : 0)
              << ", fma=" << (avx2_info.cpuid_fma ? 1 : 0)
              << ", osxsave=" << (avx2_info.cpuid_osxsave ? 1 : 0)
              << ", xgetbv=" << (avx2_info.xgetbv_xmm_ymm ? 1 : 0) << ")\n"
              << " FFTW3f     : " << kFftwStatus << "\n"
              << " Protocol   : timed_samples=" << opts.timed_samples
              << " | warmup=" << (opts.warmup_override.has_value()
                                    ? std::to_string(*opts.warmup_override)
                                    : std::string("max(100,4*batch)"))
              << " | batch=" << (opts.batch_override.has_value()
                                   ? std::to_string(*opts.batch_override)
                                   : std::string("deterministic{256:500,1024:100,4096:25,16384:5,65536:1}"))
              << "\n"
              << "------------------------------------------------------------------------------------------------------------------------------------------------------\n"
              << std::left
              << std::setw(7)  << "N"
              << std::setw(15) << "Engine"
              << std::setw(10) << "Plan(us)"
              << std::setw(9)  << "Aux(B)"
              << std::setw(6)  << "Batch"
              << std::setw(10) << "Med(us)"
              << std::setw(10) << "P95(us)"
              << std::setw(10) << "IQR(us)"
              << std::setw(10) << "Std(us)"
              << std::setw(10) << "Min(us)"
              << std::setw(10) << "Max(us)"
              << std::setw(9)  << "MS/s"
              << std::setw(9)  << "GFLOP/s"
              << std::setw(9)  << "vsBasic"
              << std::setw(9)  << "vsPlan"
              << "\n"
              << "------------------------------------------------------------------------------------------------------------------------------------------------------\n";

    if (!avx2_ok) {
        std::cout << "[SKIP] Avx2Fft unavailable on this host/configuration "
                  << "(avx=" << (avx2_info.cpuid_avx ? 1 : 0)
                  << ", avx2=" << (avx2_info.cpuid_avx2 ? 1 : 0)
                  << ", fma=" << (avx2_info.cpuid_fma ? 1 : 0)
                  << ", osxsave=" << (avx2_info.cpuid_osxsave ? 1 : 0)
                  << ", xgetbv=" << (avx2_info.xgetbv_xmm_ymm ? 1 : 0)
                  << "); skipping avx2 rows.\n"
                  << "------------------------------------------------------------------------------------------------------------------------------------------------------\n";
    }
}

void print_row(const BenchmarkRow& r) {
    std::cout << std::left
              << std::setw(7)  << r.fft_size
              << std::setw(15) << r.engine_id
              << std::fixed
              << std::setprecision(2) << std::setw(10) << r.plan_time_us
              << std::setw(9)  << r.aux_memory_bytes
              << std::setw(6)  << r.batch_size
              << std::setprecision(3) << std::setw(10) << r.median_us
              << std::setw(10) << r.p95_us
              << std::setw(10) << r.iqr_us
              << std::setw(10) << r.stddev_us
              << std::setw(10) << r.min_us
              << std::setw(10) << r.max_us
              << std::setprecision(2) << std::setw(9)  << r.throughput_msps
              << std::setprecision(3) << std::setw(9)  << r.est_gflops
              << std::setprecision(3) << std::setw(9)  << r.speedup_vs_basic
              << std::setprecision(3) << std::setw(9)  << r.speedup_vs_planned
              << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    CliOptions opts;
    opts.profile = infer_profile_from_argv0(argc > 0 ? argv[0] : nullptr);

    for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
        const std::string arg = argv[arg_idx];
        if (arg == "--help" || arg == "-h") {
            print_usage(argc > 0 ? argv[0] : nullptr);
            return 0;
        } else if (arg == "--profile") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --profile requires an argument (<scalar|compiler-auto>).\n";
                return 1;
            }
            const std::string val = argv[++arg_idx];
            if (val != "scalar" && val != "compiler-auto") {
                std::cerr << "Error: Invalid --profile '" << val << "'. Expected 'scalar' or 'compiler-auto'.\n";
                return 1;
            }
            opts.profile = val;
            opts.profile_explicit = true;
        } else if (arg == "--csv") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --csv requires a file path argument.\n";
                return 1;
            }
            opts.csv_path = std::filesystem::path(argv[++arg_idx]);
        } else if (arg == "--size") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --size requires an argument.\n";
                return 1;
            }
            const std::string val = argv[++arg_idx];
            const auto parsed = parse_unsigned_arg(val, false);
            if (!parsed.has_value() || *parsed > kMaxSupportedFftSize || !std::has_single_bit(*parsed)) {
                std::cerr << "Error: Invalid --size '" << val
                          << "'. Must be a power of two in [1, " << kMaxSupportedFftSize << "].\n";
                return 1;
            }
            opts.sizes = {*parsed};
        } else if (arg == "--iterations") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --iterations requires an argument.\n";
                return 1;
            }
            const std::string val = argv[++arg_idx];
            const auto parsed = parse_unsigned_arg(val, false);
            if (!parsed.has_value()) {
                std::cerr << "Error: Invalid --iterations '" << val << "'. Must be > 0.\n";
                return 1;
            }
            opts.timed_samples = *parsed;
        } else if (arg == "--warmup") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --warmup requires an argument.\n";
                return 1;
            }
            const std::string val = argv[++arg_idx];
            const auto parsed = parse_unsigned_arg(val, true);
            if (!parsed.has_value()) {
                std::cerr << "Error: Invalid --warmup '" << val << "'. Must be >= 0.\n";
                return 1;
            }
            opts.warmup_override = *parsed;
        } else if (arg == "--batch") {
            if (arg_idx + 1 >= argc) {
                std::cerr << "Error: --batch requires an argument (<B|auto>).\n";
                return 1;
            }
            const std::string val = argv[++arg_idx];
            if (val == "auto") {
                opts.batch_override.reset();
            } else {
                const auto parsed = parse_unsigned_arg(val, false);
                if (!parsed.has_value()) {
                    std::cerr << "Error: Invalid --batch '" << val << "'. Expected positive integer or 'auto'.\n";
                    return 1;
                }
                opts.batch_override = *parsed;
            }
        } else if (arg == "--simulate-no-avx2") {
            opts.simulate_no_avx2 = true;
        } else {
            std::cerr << "Error: Unknown option '" << arg << "'. Use --help for usage.\n";
            return 1;
        }
    }

    const std::string inferred = infer_profile_from_argv0(argc > 0 ? argv[0] : nullptr);
    if (opts.profile_explicit && inferred != "unspecified" && inferred != opts.profile) {
        std::cerr << "Warning: --profile '" << opts.profile
                  << "' differs from binary-inferred profile '" << inferred << "'.\n";
    }

    try {
        std::optional<sdr::dsp::ScopedAvx2SupportOverride> sim_no_avx2_guard;
        if (opts.simulate_no_avx2) {
            sim_no_avx2_guard.emplace(sdr::dsp::Avx2SupportInfo{});
        }

        const sdr::dsp::Avx2SupportInfo avx2_info = sdr::dsp::query_avx2_support();
        const bool avx2_ok = avx2_info.is_supported();

        print_banner(opts.profile, opts, avx2_info);
        std::vector<BenchmarkRow> all_rows;

        for (const size_t n : opts.sizes) {
            const std::vector<std::complex<float>> in = generate_test_signal(n);
            std::vector<std::complex<float>> basic_out(n);
            std::vector<std::complex<float>> out(n);

            BenchmarkRow basic_row = benchmark_engine<sdr::dsp::BasicFft>(
                opts.profile, "basic", false, avx2_ok, n, in, basic_out, opts);

            std::fill(out.begin(), out.end(), std::complex<float>{0.0f, 0.0f});
            BenchmarkRow planned_row = benchmark_engine<sdr::dsp::PlannedScalarFft>(
                opts.profile, "planned_scalar", false, avx2_ok, n, in, out, opts);

            const double planned_rel_l2 = compute_relative_l2_diff(out, basic_out);
            if (!std::isfinite(planned_rel_l2) || planned_rel_l2 > kParityRelL2Threshold) {
                std::cerr << "Error: PlannedScalarFft vs BasicFft parity check failed at N=" << n
                          << " (rel_l2=" << planned_rel_l2 << ").\n";
                return 1;
            }

            const double basic_med = basic_row.median_us;
            const double planned_med = planned_row.median_us;
            const double basic_over_planned = (basic_med > 0.0 && planned_med > 0.0)
                ? (basic_med / planned_med)
                : 0.0;

            basic_row.speedup_vs_basic = 1.0;
            basic_row.speedup_vs_planned = (basic_med > 0.0 && planned_med > 0.0)
                ? (planned_med / basic_med)
                : 0.0;
            basic_row.speedup_basic_over_planned = basic_over_planned;

            planned_row.speedup_vs_basic = basic_over_planned;
            planned_row.speedup_vs_planned = 1.0;
            planned_row.speedup_basic_over_planned = basic_over_planned;

            print_row(basic_row);
            print_row(planned_row);
            all_rows.push_back(std::move(basic_row));
            all_rows.push_back(std::move(planned_row));

            double avx2_over_planned = 0.0;
            double avx2_rel_l2 = 0.0;
            if (avx2_ok) {
                std::fill(out.begin(), out.end(), std::complex<float>{0.0f, 0.0f});
                BenchmarkRow avx2_row = benchmark_engine<sdr::dsp::Avx2Fft>(
                    opts.profile, "avx2", false, avx2_ok, n, in, out, opts);

                avx2_rel_l2 = compute_relative_l2_diff(out, basic_out);
                if (!std::isfinite(avx2_rel_l2) || avx2_rel_l2 > kParityRelL2Threshold) {
                    std::cerr << "Error: Avx2Fft vs BasicFft parity check failed at N=" << n
                              << " (rel_l2=" << avx2_rel_l2 << ").\n";
                    return 1;
                }

                avx2_row.speedup_vs_basic = (basic_med > 0.0 && avx2_row.median_us > 0.0)
                    ? (basic_med / avx2_row.median_us)
                    : 0.0;
                avx2_over_planned = (planned_med > 0.0 && avx2_row.median_us > 0.0)
                    ? (planned_med / avx2_row.median_us)
                    : 0.0;
                avx2_row.speedup_vs_planned = avx2_over_planned;
                avx2_row.speedup_basic_over_planned = basic_over_planned;

                print_row(avx2_row);
                all_rows.push_back(std::move(avx2_row));
            }

#if defined(SDR_ENABLE_FFTW) && SDR_ENABLE_FFTW
            std::fill(out.begin(), out.end(), std::complex<float>{0.0f, 0.0f});
            BenchmarkRow fftw_row = benchmark_engine<sdr::dsp::FftwEngine>(
                opts.profile, "fftw", true, avx2_ok, n, in, out, opts);

            const double fftw_rel_l2 = compute_relative_l2_diff(out, basic_out);
            if (!std::isfinite(fftw_rel_l2) || fftw_rel_l2 > kParityRelL2Threshold) {
                std::cerr << "Error: FftwEngine vs BasicFft parity check failed at N=" << n
                          << " (rel_l2=" << fftw_rel_l2 << ").\n";
                return 1;
            }

            fftw_row.speedup_vs_basic = (basic_med > 0.0 && fftw_row.median_us > 0.0)
                ? (basic_med / fftw_row.median_us)
                : 0.0;
            fftw_row.speedup_vs_planned = (planned_med > 0.0 && fftw_row.median_us > 0.0)
                ? (planned_med / fftw_row.median_us)
                : 0.0;
            fftw_row.speedup_basic_over_planned = basic_over_planned;

            print_row(fftw_row);
            all_rows.push_back(std::move(fftw_row));
#endif
            std::cout << "  -> N=" << n
                      << " | Basic/Planned speedup = " << std::fixed << std::setprecision(3) << basic_over_planned << "x"
                      << " | Planned vs Basic rel_L2 = " << std::scientific << std::setprecision(2) << planned_rel_l2;
            if (avx2_ok) {
                std::cout << " | Planned/Avx2 speedup = " << std::fixed << std::setprecision(3) << avx2_over_planned << "x"
                          << " | Avx2 vs Basic rel_L2 = " << std::scientific << std::setprecision(2) << avx2_rel_l2;
            } else {
                std::cout << " | Avx2Fft = SKIPPED (unsupported)";
            }
            std::cout << std::defaultfloat << "\n"
                      << "------------------------------------------------------------------------------------------------------------------------------------------------------\n";
        }

        if (opts.csv_path.has_value()) {
            const std::filesystem::path csv_path = *opts.csv_path;
            const std::filesystem::path meta_path = companion_meta_path(csv_path);
            write_csv_file(csv_path, all_rows);
            write_meta_json_file(
                meta_path,
                (argc > 0 && argv[0] != nullptr) ? argv[0] : "sdr_fft_benchmark",
                opts.profile,
                opts,
                avx2_info);
            std::cout << "Wrote CSV      : " << csv_path.string() << "\n"
                      << "Wrote metadata : " << meta_path.string() << "\n";
        }

        std::cout << "======================================================================================================================================================\n";
    } catch (const std::exception& e) {
        std::cerr << "Fatal benchmark error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
