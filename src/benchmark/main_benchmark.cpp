#include "sdr/dsp/fftw_engine.hpp"
#include "sdr/telemetry/stage_timer.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct BenchmarkResult {
    size_t fft_size{0};
    double plan_time_ms{0.0};
    double mean_us{0.0};
    double median_us{0.0};
    double min_us{0.0};
    double max_us{0.0};
    double throughput_msps{0.0};
    double estimated_gflops{0.0}; // 5 * N * log2(N) / t
};

BenchmarkResult run_benchmark_for_size(size_t n, size_t warmup_iters, size_t timed_iters) {
    BenchmarkResult res;
    res.fft_size = n;

    sdr::telemetry::StageTimer plan_timer;
    sdr::dsp::FftwEngine engine(n);
    res.plan_time_ms = plan_timer.elapsed_ms();

    std::vector<std::complex<float>> in(n);
    std::vector<std::complex<float>> out(n);

    constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
    const float f1 = 0.125f;
    const float f2 = 0.314f;
    for (size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i);
        const float re = std::cos(kTwoPi * f1 * t) + 0.5f * std::cos(kTwoPi * f2 * t);
        const float im = std::sin(kTwoPi * f1 * t) + 0.5f * std::sin(kTwoPi * f2 * t);
        in[i] = std::complex<float>(re, im);
    }

    for (size_t i = 0; i < warmup_iters; ++i) {
        engine.execute(in.data(), out.data());
    }

    std::vector<double> durations_us;
    durations_us.reserve(timed_iters);

    for (size_t i = 0; i < timed_iters; ++i) {
        sdr::telemetry::StageTimer timer;
        engine.execute(in.data(), out.data());
        durations_us.push_back(static_cast<double>(timer.elapsed_ns()) / 1000.0);
    }

    if (durations_us.empty()) {
        return res;
    }

    std::sort(durations_us.begin(), durations_us.end());

    const double sum = std::accumulate(durations_us.begin(), durations_us.end(), 0.0);
    res.mean_us = sum / static_cast<double>(durations_us.size());
    res.median_us = durations_us[durations_us.size() / 2];
    res.min_us = durations_us.front();
    res.max_us = durations_us.back();

    res.throughput_msps = (res.mean_us > 0.0) ? (static_cast<double>(n) / res.mean_us) : 0.0;

    if (n > 0 && res.mean_us > 0.0) {
        const double flops = 5.0 * static_cast<double>(n) * (std::log2(static_cast<double>(n)));
        res.estimated_gflops = (flops / (res.mean_us * 1e-6)) / 1e9;
    } else {
        res.estimated_gflops = 0.0;
    }

    return res;
}

void print_banner() {
    std::cout << "========================================================================================\n";
    std::cout << "        Real-Time SDR FFTW3 Single-Precision (fftw3f) Performance Benchmark            \n";
    std::cout << "========================================================================================\n";
    std::cout << " Architecture: Linux x86-64 | C++20 | Single Precision Complex Forward 1D FFT\n";
    std::cout << " Warmup: 100 iterations | Timed: 2,000 iterations per transform size\n";
    std::cout << "----------------------------------------------------------------------------------------\n";
    std::cout << std::left
              << std::setw(8)  << "Size (N)"
              << std::setw(14) << "Plan Time(ms)"
              << std::setw(12) << "Min (us)"
              << std::setw(12) << "Median (us)"
              << std::setw(12) << "Mean (us)"
              << std::setw(12) << "Max (us)"
              << std::setw(14) << "Throughput(MSps)"
              << std::setw(10) << "Est. GFLOPS"
              << "\n";
    std::cout << "----------------------------------------------------------------------------------------\n";
}

void print_row(const BenchmarkResult& r) {
    std::cout << std::left
              << std::setw(8)  << r.fft_size
              << std::fixed << std::setprecision(3)
              << std::setw(14) << r.plan_time_ms
              << std::setprecision(2)
              << std::setw(12) << r.min_us
              << std::setw(12) << r.median_us
              << std::setw(12) << r.mean_us
              << std::setw(12) << r.max_us
              << std::setprecision(1)
              << std::setw(14) << r.throughput_msps
              << std::setprecision(2)
              << std::setw(10) << r.estimated_gflops
              << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    size_t warmup_iters = 100;
    size_t timed_iters = 2000;
    std::vector<size_t> sizes = {1024, 2048, 4096, 8192, 16384};

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: sdr_fftw_benchmark [options]\n"
                      << "Options:\n"
                      << "  --size <N>          Run benchmark for a single specific FFT size (must be > 0)\n"
                      << "  --iterations <M>    Number of timed iterations (default: 2000, must be > 0)\n"
                      << "  --warmup <W>        Number of warmup iterations (default: 100, must be >= 0)\n"
                      << "  --help, -h          Display this help message\n";
            return 0;
        } else if (arg == "--size") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --size requires an argument.\n";
                return 1;
            }
            try {
                std::string val = argv[++i];
                if (!val.empty() && val[0] == '-') {
                    std::cerr << "Error: --size must be a positive integer.\n";
                    return 1;
                }
                size_t pos = 0;
                unsigned long parsed = std::stoul(val, &pos);
                if (pos != val.size() || parsed == 0) {
                    std::cerr << "Error: Invalid FFT size '" << val << "'. Must be a positive integer.\n";
                    return 1;
                }
                sizes = {static_cast<size_t>(parsed)};
            } catch (const std::exception& e) {
                std::cerr << "Error parsing --size: " << e.what() << "\n";
                return 1;
            }
        } else if (arg == "--iterations") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --iterations requires an argument.\n";
                return 1;
            }
            try {
                std::string val = argv[++i];
                if (!val.empty() && val[0] == '-') {
                    std::cerr << "Error: --iterations must be greater than 0.\n";
                    return 1;
                }
                size_t pos = 0;
                unsigned long parsed = std::stoul(val, &pos);
                if (pos != val.size() || parsed == 0) {
                    std::cerr << "Error: --iterations must be greater than 0.\n";
                    return 1;
                }
                timed_iters = static_cast<size_t>(parsed);
            } catch (const std::exception& e) {
                std::cerr << "Error parsing --iterations: " << e.what() << "\n";
                return 1;
            }
        } else if (arg == "--warmup") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --warmup requires an argument.\n";
                return 1;
            }
            try {
                std::string val = argv[++i];
                if (!val.empty() && val[0] == '-') {
                    std::cerr << "Error: --warmup cannot be negative.\n";
                    return 1;
                }
                size_t pos = 0;
                unsigned long parsed = std::stoul(val, &pos);
                if (pos != val.size()) {
                    std::cerr << "Error: Invalid warmup count '" << val << "'. Must be >= 0.\n";
                    return 1;
                }
                warmup_iters = static_cast<size_t>(parsed);
            } catch (const std::exception& e) {
                std::cerr << "Error parsing --warmup: " << e.what() << "\n";
                return 1;
            }
        } else {
            std::cerr << "Error: Unknown option '" << arg << "'. Use --help for usage.\n";
            return 1;
        }
    }

    print_banner();

    for (size_t n : sizes) {
        auto result = run_benchmark_for_size(n, warmup_iters, timed_iters);
        print_row(result);
    }

    std::cout << "========================================================================================\n";
    std::cout << " Benchmark completed successfully.\n\n";

    return 0;
}
