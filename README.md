# SDR Spectrum Analyzer and Waterfall Viewer

C++20 desktop application for real-time I/Q signal acquisition, multithreaded DSP processing, and OpenGL spectrum visualization.

Acquisition callbacks copy incoming I/Q blocks from a pre-allocated buffer pool (`BufferPool`) into bounded queues (`BoundedQueue`) for the DSP worker and an optional raw I/Q file recorder (`FileRecorder`). The DSP worker publishes calibrated power spectral density (PSD) frames to the render loop through a lock-free single-producer, single-consumer triple buffer (`LockFreeTripleBuffer`).

## Capabilities

- Signal sources: synthetic generator (single tone, dual tone, Gaussian noise), paced `.wav` and raw uint8 `.iq` file playback with pause and loop, and optional `librtlsdr` hardware capture.
- DSP pipeline: uint8, int16, and float32 I/Q normalization, non-overlapping frame assembly, Rectangular/Hann/Hamming/Blackman windows, two-sided PSD with `fftshift`, linear EMA averaging, and dBFS/Hz conversion.
- Four `IFftEngine` backends for power-of-two sizes from 1 to 65536: reference scalar (`BasicFft`), planned SoA scalar (`PlannedScalarFft`), AVX2 + FMA (`Avx2Fft`), and optional single-precision FFTW3 (`FftwEngine`).
- Kernel ISA isolation: `-mavx2 -mfma` applies only to `src/dsp/avx2_fft_kernel.cpp`. At runtime, `CPUID` and `XGETBV` checks verify CPU and OS YMM support before enabling `Avx2Fft`, falling back to another engine if unsupported.
- Desktop interface (GLFW, OpenGL 3.3 Core, Dear ImGui, ImPlot): aligned PSD plot with peak hold and median noise-floor estimate, cyclic waterfall spectrogram with frequency/time axes and dBFS colorbar, runtime FFT engine switcher, stage latency telemetry, and a dismissible error banner.

## Repository Layout

```text
.
├── CMakeLists.txt
├── README.md
├── include/sdr/
│   ├── core/          # BufferPool, BoundedQueue, SampleBlock, SampleFormat
│   ├── source/        # IDataSource, SyntheticSource, FileSource, FileRecorder, RtlSdrSource
│   ├── dsp/           # DspPipeline, IFftEngine, BasicFft, PlannedScalarFft, Avx2Fft, FftwEngine, Framer, PsdCalculator, window, normalizer, AlignedFloatBuffer
│   ├── telemetry/     # TelemetryRegistry, StageTimer
│   └── gui/           # SdrApp, DesktopWindow, ControlPanels, GlWaterfall, PsdPlot, LockFreeTripleBuffer
├── src/
│   ├── core/          # buffer_pool.cpp
│   ├── source/        # synthetic_source.cpp, file_source.cpp, file_recorder.cpp, rtl_sdr_source.cpp
│   ├── dsp/           # dsp_pipeline.cpp, fft_engine_factory.cpp, basic_fft.cpp, planned_scalar_fft.cpp, avx2_fft.cpp, avx2_fft_kernel.cpp, fftw_engine.cpp
│   ├── gui/           # app.cpp, desktop_window.cpp, control_panels.cpp, gl_waterfall.cpp, psd_plot.cpp
│   ├── benchmark/     # fft_benchmark.cpp, main_benchmark.cpp
│   └── main.cpp       # Entry point for sdr_viewer
└── third_party/
    ├── fftw3/         # Fallback fftw3.h header when system dev headers are absent
    ├── imgui/         # Dear ImGui core, GLFW backend, OpenGL3 backend
    ├── implot/        # ImPlot core plotting library
    └── rtlsdr/        # Fallback rtl-sdr.h header when system dev headers are absent
```

## Prerequisites

- C++20 compiler with `<stop_token>` and `std::jthread` support (GCC 11+ or Clang 14+)
- CMake 3.20 or newer
- OpenGL, GLFW 3.3+, and POSIX threads (`pthreads`)
- Optional: `libfftw3f` (`FFTW3` single-precision) and `librtlsdr`

On Fedora:

```bash
sudo dnf install gcc-c++ cmake fftw-devel-single rtl-sdr-devel mesa-libGL-devel glfw-devel
```

On Ubuntu / Debian:

```bash
sudo apt install g++ cmake libfftw3-dev librtlsdr-dev libgl1-mesa-dev libglfw3-dev
```

## Build Options and Commands

| Option | Default | Effect |
|---|---|---|
| `ENABLE_FFTW` | `ON` if `libfftw3f` is found, else `OFF` | Enables `FftwEngine` and `sdr_fftw_benchmark` |
| `ENABLE_RTLSDR` | `OFF` | Links `librtlsdr` into `RtlSdrSource`; uses a stub when `OFF` |
| `BUILD_BENCHMARK` | `ON` | Builds `sdr_fft_benchmark_scalar`, `sdr_fft_benchmark_auto`, and `sdr_fftw_benchmark` |
| `ENABLE_ASAN` | `OFF` | Compiles and links with AddressSanitizer and UBSan |
| `ENABLE_TSAN` | `OFF` | Compiles and links with ThreadSanitizer |

Out-of-source Release build with FFTW3 enabled:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_FFTW=ON -DBUILD_BENCHMARK=ON
cmake --build build -j$(nproc)
```

Out-of-source Release build without FFTW3 (custom C++20 FFT engines only):

```bash
cmake -S . -B build_nofftw -DCMAKE_BUILD_TYPE=Release -DENABLE_FFTW=OFF -DBUILD_BENCHMARK=ON
cmake --build build_nofftw -j$(nproc)
```

Out-of-source Release build with RTL-SDR hardware support:

```bash
cmake -S . -B build_rtlsdr -DCMAKE_BUILD_TYPE=Release -DENABLE_RTLSDR=ON -DENABLE_FFTW=ON
cmake --build build_rtlsdr -j$(nproc)
```

## Running `sdr_viewer`

Launch the interactive desktop GUI with the default synthetic tone source (falls back to headless streaming if no X11 or Wayland display is available):

```bash
./build/sdr_viewer
```

Run a headless streaming demonstration or replay a `.wav` / raw uint8 `.iq` capture:

```bash
./build/sdr_viewer --demo --duration 3 --fft-engine avx2
./build/sdr_viewer --demo --duration 3 --fft-engine planned
./build/sdr_viewer --file path/to/capture.wav --fft-engine avx2
./build/sdr_viewer --help
```

Supported CLI options for `sdr_viewer`:

- `--demo`, `--headless`: run without opening a GLFW window
- `--duration <sec>`: demo duration in seconds (default `3`)
- `--source <type>`: `tone` (default), `dualtone`, `noise`, `file`, or `rtlsdr`
- `--file <path>`: path to a `.wav` or `.iq` recording (selects `file` source)
- `--rate <sps>`: sample rate in Hz (default `2400000`)
- `--freq <hz>`: center frequency in Hz (default `100000000`)
- `--fft <size>`: FFT size (custom engines accept powers of two in `[1, 65536]`; GUI selector offers `1024` to `16384`)
- `--fft-engine <type>`: `basic`, `planned`, `avx2`, or `fftw` (default `fftw` when enabled, else `planned`)
- `--colormap <type>`: `turbo` (default), `viridis`, `inferno`, or `grayscale`
- `--export-waterfall <path>`: export the waterfall spectrogram on exit (`.ppm` or `.bmp`)

## Running the Benchmarks

Compare `BasicFft`, `PlannedScalarFft`, `Avx2Fft`, and optional single-threaded `FftwEngine` in non-vectorized (`scalar`) and auto-vectorized (`compiler-auto`) custom kernel profiles:

```bash
./build/sdr_fft_benchmark_scalar --size 4096 --iterations 50
./build/sdr_fft_benchmark_auto --csv /tmp/fft_auto.csv
./build/sdr_fft_benchmark_auto --size 1024 --iterations 10 --simulate-no-avx2
```

When `ENABLE_FFTW=ON` and `BUILD_BENCHMARK=ON`, the standalone FFTW3 benchmark is also available:

```bash
./build/sdr_fftw_benchmark --size 4096 --iterations 1000 --warmup 100
```
