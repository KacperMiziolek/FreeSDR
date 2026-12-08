#include "sdr/dsp/fftw_engine.hpp"
#include <fftw3.h>
#include <mutex>

namespace sdr::dsp {

// FFTW3 planner routines are not reentrant and must be serialized across instances.
static std::mutex s_planner_mutex;

FftwEngine::FftwEngine(size_t initial_fft_size) {
    if (initial_fft_size > 0) {
        init(initial_fft_size);
    }
}

FftwEngine::~FftwEngine() {
    cleanup();
}

void* FftwEngine::get_or_create_plan(size_t size) {
    if (size == 0) {
        return nullptr;
    }

    auto it = plan_cache_.find(size);
    if (it != plan_cache_.end()) {
        return it->second.plan;
    }

    std::lock_guard<std::mutex> lock(s_planner_mutex);

    it = plan_cache_.find(size);
    if (it != plan_cache_.end()) {
        return it->second.plan;
    }

    void* in_buf = fftwf_malloc(sizeof(fftwf_complex) * size);
    void* out_buf = fftwf_malloc(sizeof(fftwf_complex) * size);

    fftwf_plan plan = fftwf_plan_dft_1d(
        static_cast<int>(size),
        static_cast<fftwf_complex*>(in_buf),
        static_cast<fftwf_complex*>(out_buf),
        FFTW_FORWARD,
        FFTW_ESTIMATE
    );

    plan_cache_[size] = PlanEntry{plan, in_buf, out_buf};
    return plan;
}

void FftwEngine::cleanup() {
    std::lock_guard<std::mutex> lock(s_planner_mutex);

    for (auto& [size, entry] : plan_cache_) {
        (void)size;
        if (entry.plan) {
            fftwf_destroy_plan(static_cast<fftwf_plan>(entry.plan));
            entry.plan = nullptr;
        }
        if (entry.in_buf) {
            fftwf_free(entry.in_buf);
            entry.in_buf = nullptr;
        }
        if (entry.out_buf) {
            fftwf_free(entry.out_buf);
            entry.out_buf = nullptr;
        }
    }
    plan_cache_.clear();
    active_plan_ = nullptr;
    fft_size_ = 0;
}

void FftwEngine::init(size_t fft_size) {
    if (fft_size == 0) {
        return;
    }
    if (fft_size == fft_size_ && active_plan_) {
        return;
    }

    fft_size_ = fft_size;
    active_plan_ = get_or_create_plan(fft_size_);
}

void FftwEngine::execute(const std::complex<float>* in, std::complex<float>* out) {
    if (!active_plan_ || !in || !out) {
        return;
    }

    fftwf_execute_dft(
        static_cast<fftwf_plan>(active_plan_),
        reinterpret_cast<fftwf_complex*>(const_cast<std::complex<float>*>(in)),
        reinterpret_cast<fftwf_complex*>(out)
    );
}

std::string FftwEngine::name() const noexcept {
    return "FFTW3 Single-Precision (fftwf)";
}

} // namespace sdr::dsp
