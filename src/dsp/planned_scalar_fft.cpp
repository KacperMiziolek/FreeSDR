#include "sdr/dsp/planned_scalar_fft.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace sdr::dsp {

namespace {

// Combined AoS -> SoA input load with precomputed bit-reversal permutation.
// work_re/work_im are guaranteed 32-byte aligned; public `in` has only 4-byte alignment.
void aos_to_soa_bitrev(
    const std::complex<float>* __restrict__ in,
    const uint32_t* __restrict__ bit_rev,
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    size_t n) noexcept
{
    float* __restrict__ re = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(re_raw);
    float* __restrict__ im = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(im_raw);

    for (size_t i = 0; i < n; ++i) {
        const std::complex<float>& sample = in[bit_rev[i]];
        re[i] = sample.real();
        im[i] = sample.imag();
    }
}

// Non-virtual scalar radix-2 DIT butterfly stage on contiguous SoA workspaces.
// Note: tw_re/tw_im are stage slices at offset (half - 1) and are NOT 32-byte aligned
// for half >= 2, so std::assume_aligned must ONLY be applied to re_raw and im_raw.
void butterfly_stage_scalar(
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    const float* __restrict__ tw_re,
    const float* __restrict__ tw_im,
    size_t n,
    size_t half) noexcept
{
    float* __restrict__ re = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(re_raw);
    float* __restrict__ im = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(im_raw);

    if (half == 1) {
        // Stage 0 fast path: W_2^0 = 1 + 0j eliminates inner-loop setup and complex muls.
        for (size_t base = 0; base < n; base += 2) {
            const float ur = re[base];
            const float ui = im[base];
            const float xr = re[base + 1];
            const float xi = im[base + 1];

            re[base] = ur + xr;
            im[base] = ui + xi;
            re[base + 1] = ur - xr;
            im[base + 1] = ui - xi;
        }
        return;
    }

    const size_t step = half << 1U;
    for (size_t base = 0; base < n; base += step) {
        float* __restrict__ re0 = re + base;
        float* __restrict__ im0 = im + base;
        float* __restrict__ re1 = re0 + half;
        float* __restrict__ im1 = im0 + half;

        for (size_t j = 0; j < half; ++j) {
            const float wr = tw_re[j];
            const float wi = tw_im[j];
            const float xr = re1[j];
            const float xi = im1[j];

            const float tr = wr * xr - wi * xi;
            const float ti = wr * xi + wi * xr;

            const float ur = re0[j];
            const float ui = im0[j];

            re0[j] = ur + tr;
            im0[j] = ui + ti;
            re1[j] = ur - tr;
            im1[j] = ui - ti;
        }
    }
}

void soa_to_aos(
    const float* __restrict__ re_raw,
    const float* __restrict__ im_raw,
    std::complex<float>* __restrict__ out,
    size_t n) noexcept
{
    const float* __restrict__ re = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(re_raw);
    const float* __restrict__ im = std::assume_aligned<PlannedScalarFft::kSimdAlignment>(im_raw);

    for (size_t i = 0; i < n; ++i) {
        out[i] = std::complex<float>(re[i], im[i]);
    }
}

} // namespace

PlannedScalarFft::PlannedScalarFft(size_t initial_fft_size) {
    if (initial_fft_size > 0) {
        init(initial_fft_size);
    }
}

void PlannedScalarFft::init(size_t fft_size) {
    if (fft_size == 0 || fft_size > kMaxFftSize || !std::has_single_bit(fft_size)) {
        throw std::invalid_argument(
            "PlannedScalarFft::init: fft_size must be a power of two in [1, 65536].");
    }

    if (fft_size == fft_size_ && work_re_.size() == fft_size && work_im_.size() == fft_size) {
        return;
    }

    // Prepare all tables and aligned SoA buffers in temporaries for strong exception safety.
    std::vector<uint32_t> next_bit_rev(fft_size, 0U);
    const unsigned log2_n = static_cast<unsigned>(std::countr_zero(fft_size));
    for (size_t i = 1; i < fft_size; ++i) {
        next_bit_rev[i] = (next_bit_rev[i >> 1U] >> 1U) |
                          ((static_cast<uint32_t>(i) & 1U) << (log2_n - 1U));
    }

    const size_t twiddle_count = fft_size - 1;
    AlignedFloatBuffer next_tw_re;
    AlignedFloatBuffer next_tw_im;
    next_tw_re.allocate(twiddle_count);
    next_tw_im.allocate(twiddle_count);

    if (twiddle_count > 0) {
        float* tw_re_ptr = next_tw_re.data();
        float* tw_im_ptr = next_tw_im.data();

        // Store per-stage twiddles sequentially at offset = half - 1 so inner butterfly
        // loops read tw_re[j], tw_im[j] with unit stride. Angles are evaluated in double
        // before casting to float to eliminate iterative phase drift.
        for (size_t half = 1; half < fft_size; half <<= 1U) {
            const size_t len = half << 1U;
            const size_t offset = half - 1;
            const double angle_step = -2.0 * std::numbers::pi_v<double> / static_cast<double>(len);
            for (size_t j = 0; j < half; ++j) {
                const double angle = angle_step * static_cast<double>(j);
                tw_re_ptr[offset + j] = static_cast<float>(std::cos(angle));
                tw_im_ptr[offset + j] = static_cast<float>(std::sin(angle));
            }
        }
    }

    AlignedFloatBuffer next_work_re;
    AlignedFloatBuffer next_work_im;
    next_work_re.allocate(fft_size);
    next_work_im.allocate(fft_size);

    bit_rev_ = std::move(next_bit_rev);
    twiddles_re_ = std::move(next_tw_re);
    twiddles_im_ = std::move(next_tw_im);
    work_re_ = std::move(next_work_re);
    work_im_ = std::move(next_work_im);
    fft_size_ = fft_size;
}

void PlannedScalarFft::execute(const std::complex<float>* in, std::complex<float>* out) {
    if (fft_size_ == 0) {
        throw std::logic_error("PlannedScalarFft::execute: engine is not initialized.");
    }
    if (in == nullptr || out == nullptr) {
        throw std::invalid_argument(
            "PlannedScalarFft::execute: null input or output buffer.");
    }

    const auto in_addr = reinterpret_cast<std::uintptr_t>(in);
    const auto out_addr = reinterpret_cast<std::uintptr_t>(out);
    const std::uintptr_t byte_len =
        static_cast<std::uintptr_t>(fft_size_) * sizeof(std::complex<float>);
    const std::uintptr_t addr_dist =
        (in_addr >= out_addr) ? (in_addr - out_addr) : (out_addr - in_addr);
    if (addr_dist < byte_len) {
        throw std::invalid_argument(
            "PlannedScalarFft::execute: input and output buffers must not overlap.");
    }

    if (fft_size_ == 1) {
        out[0] = in[0];
        return;
    }

    float* __restrict__ re = work_re_.data();
    float* __restrict__ im = work_im_.data();
    const float* tw_re_base = twiddles_re_.data();
    const float* tw_im_base = twiddles_im_.data();

    aos_to_soa_bitrev(in, bit_rev_.data(), re, im, fft_size_);

    for (size_t half = 1; half < fft_size_; half <<= 1U) {
        const size_t offset = half - 1;
        butterfly_stage_scalar(
            re, im, tw_re_base + offset, tw_im_base + offset, fft_size_, half);
    }

    soa_to_aos(re, im, out, fft_size_);
}

std::string PlannedScalarFft::name() const noexcept {
    return "Planned Scalar Radix-2 DIT (SoA)";
}

size_t PlannedScalarFft::auxiliary_memory_bytes() const noexcept {
    if (fft_size_ == 0) {
        return 0;
    }
    return bit_rev_.size() * sizeof(uint32_t)
         + twiddles_re_.bytes() + twiddles_im_.bytes()
         + work_re_.bytes() + work_im_.bytes();
}

} // namespace sdr::dsp
