#pragma once

#include "sdr/dsp/fft_engine.hpp"
#include <unordered_map>

namespace sdr::dsp {

/// Single-precision FFTW3 (fftwf) backend with cached plans and 32-byte aligned scratch buffers.
///
/// Plan creation and destruction are serialized via a process-wide mutex because
/// FFTW3 planner routines are not reentrant. Execution uses fftwf_execute_dft()
/// so steady-state execute() performs zero heap allocations and zero locks.
class FftwEngine : public IFftEngine {
public:
    explicit FftwEngine(size_t initial_fft_size = 4096);
    ~FftwEngine() override;

    FftwEngine(const FftwEngine&) = delete;
    FftwEngine& operator=(const FftwEngine&) = delete;
    FftwEngine(FftwEngine&&) = delete;
    FftwEngine& operator=(FftwEngine&&) = delete;

    void init(size_t fft_size) override;
    void execute(const std::complex<float>* in, std::complex<float>* out) override;

    [[nodiscard]] std::string name() const noexcept override;

private:
    struct PlanEntry {
        void* plan{nullptr};
        void* in_buf{nullptr};
        void* out_buf{nullptr};
    };

    void cleanup();
    void* get_or_create_plan(size_t size);

    size_t fft_size_{0};
    void* active_plan_{nullptr};
    std::unordered_map<size_t, PlanEntry> plan_cache_;
};

} // namespace sdr::dsp
