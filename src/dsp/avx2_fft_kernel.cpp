#include "avx2_fft_kernel.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace sdr::dsp::detail {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

namespace {

constexpr size_t kAvx2Align = 32;

// Combined AoS -> SoA input load with precomputed bit-reversal permutation.
// work re/im buffers are 32-byte aligned; public `in` may have only 4-byte alignment.
void aos_to_soa_bitrev(
    const std::complex<float>* __restrict__ in,
    const uint32_t* __restrict__ bit_rev,
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    size_t n) noexcept
{
    float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);

    for (size_t i = 0; i < n; ++i) {
        const std::complex<float>& sample = in[static_cast<size_t>(bit_rev[i])];
        re[i] = sample.real();
        im[i] = sample.imag();
    }
}

// Stage 0 (half = 1, step = 2): W_2^0 = 1 + 0j (no twiddle multiplications).
void stage_half1(
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    size_t n) noexcept
{
    float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);

    if (n < 8) {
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

    const __m256 sign_mask = _mm256_setr_ps(
        0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);

    for (size_t base = 0; base < n; base += 8) {
        const __m256 vr = _mm256_load_ps(re + base);
        const __m256 vi = _mm256_load_ps(im + base);

        const __m256 er = _mm256_moveldup_ps(vr);
        const __m256 ei = _mm256_moveldup_ps(vi);
        const __m256 or_ = _mm256_xor_ps(_mm256_movehdup_ps(vr), sign_mask);
        const __m256 oi = _mm256_xor_ps(_mm256_movehdup_ps(vi), sign_mask);

        _mm256_store_ps(re + base, _mm256_add_ps(er, or_));
        _mm256_store_ps(im + base, _mm256_add_ps(ei, oi));
    }
}

// Stage 1 (half = 2, step = 4): W_4^0 = 1, W_4^1 = -j (exact swap & sign flip, zero muls).
void stage_half2(
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    size_t n) noexcept
{
    float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);

    if (n < 8) {
        // n == 4: single 4-point stage-1 block
        const float u0r = re[0];
        const float u0i = im[0];
        const float u1r = re[1];
        const float u1i = im[1];
        const float x0r = re[2];
        const float x0i = im[2];
        const float x1r = re[3];
        const float x1i = im[3];

        // j = 0: W_4^0 = 1
        re[0] = u0r + x0r;
        im[0] = u0i + x0i;
        re[2] = u0r - x0r;
        im[2] = u0i - x0i;

        // j = 1: W_4^1 = -j => x1 * (-j) = x1i - j*x1r
        re[1] = u1r + x1i;
        im[1] = u1i - x1r;
        re[3] = u1r - x1i;
        im[3] = u1i + x1r;
        return;
    }

    const __m256 sign_re = _mm256_setr_ps(
        0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign_im = _mm256_setr_ps(
        0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, 0.0f);

    for (size_t base = 0; base < n; base += 8) {
        const __m256 vr = _mm256_load_ps(re + base);
        const __m256 vi = _mm256_load_ps(im + base);

        const __m256 ur = _mm256_permute_ps(vr, 0x44);
        const __m256 ui = _mm256_permute_ps(vi, 0x44);
        const __m256 xr = _mm256_permute_ps(vr, 0xEE);
        const __m256 xi = _mm256_permute_ps(vi, 0xEE);

        const __m256 tr = _mm256_xor_ps(_mm256_blend_ps(xr, xi, 0xAA), sign_re);
        const __m256 ti = _mm256_xor_ps(_mm256_blend_ps(xi, xr, 0xAA), sign_im);

        _mm256_store_ps(re + base, _mm256_add_ps(ur, tr));
        _mm256_store_ps(im + base, _mm256_add_ps(ui, ti));
    }
}

// Stage 2 (half = 4, step = 8): 128-bit SSE + FMA butterflies across 4-element halves.
void stage_half4(
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    const float* __restrict__ tw4_re_raw,
    const float* __restrict__ tw4_im_raw,
    size_t n) noexcept
{
    float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);
    const float* __restrict__ tw4_re = std::assume_aligned<16>(tw4_re_raw);
    const float* __restrict__ tw4_im = std::assume_aligned<16>(tw4_im_raw);

    const __m128 wr = _mm_load_ps(tw4_re);
    const __m128 wi = _mm_load_ps(tw4_im);

    for (size_t base = 0; base < n; base += 8) {
        const __m128 ur = _mm_load_ps(re + base);
        const __m128 ui = _mm_load_ps(im + base);
        const __m128 xr = _mm_load_ps(re + base + 4);
        const __m128 xi = _mm_load_ps(im + base + 4);

        const __m128 tr = _mm_fmsub_ps(wr, xr, _mm_mul_ps(wi, xi));
        const __m128 ti = _mm_fmadd_ps(wr, xi, _mm_mul_ps(wi, xr));

        _mm_store_ps(re + base, _mm_add_ps(ur, tr));
        _mm_store_ps(im + base, _mm_add_ps(ui, ti));
        _mm_store_ps(re + base + 4, _mm_sub_ps(ur, tr));
        _mm_store_ps(im + base + 4, _mm_sub_ps(ui, ti));
    }
}

// Stages >= 3 (half >= 8): 8-wide 256-bit AVX2 + FMA butterflies with zero scalar tail.
void stage_half8_plus(
    float* __restrict__ re_raw,
    float* __restrict__ im_raw,
    const float* __restrict__ tw_re_raw,
    const float* __restrict__ tw_im_raw,
    size_t n,
    size_t half) noexcept
{
    float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);
    const float* __restrict__ tw_re = std::assume_aligned<kAvx2Align>(tw_re_raw);
    const float* __restrict__ tw_im = std::assume_aligned<kAvx2Align>(tw_im_raw);

    const size_t step = half << 1U;
    for (size_t base = 0; base < n; base += step) {
        float* __restrict__ re0 = re + base;
        float* __restrict__ im0 = im + base;
        float* __restrict__ re1 = re0 + half;
        float* __restrict__ im1 = im0 + half;

        for (size_t j = 0; j < half; j += 8) {
            const __m256 wr = _mm256_load_ps(tw_re + j);
            const __m256 wi = _mm256_load_ps(tw_im + j);
            const __m256 xr = _mm256_load_ps(re1 + j);
            const __m256 xi = _mm256_load_ps(im1 + j);

            // t = x * W_step^j = (wr*xr - wi*xi) + j*(wr*xi + wi*xr)
            const __m256 tr = _mm256_fmsub_ps(wr, xr, _mm256_mul_ps(wi, xi));
            const __m256 ti = _mm256_fmadd_ps(wr, xi, _mm256_mul_ps(wi, xr));

            const __m256 ur = _mm256_load_ps(re0 + j);
            const __m256 ui = _mm256_load_ps(im0 + j);

            _mm256_store_ps(re0 + j, _mm256_add_ps(ur, tr));
            _mm256_store_ps(im0 + j, _mm256_add_ps(ui, ti));
            _mm256_store_ps(re1 + j, _mm256_sub_ps(ur, tr));
            _mm256_store_ps(im1 + j, _mm256_sub_ps(ui, ti));
        }
    }
}

// SoA -> AoS output interleave using unaligned 256-bit stores (public `out` has 4-byte alignment).
void soa_to_aos(
    const float* __restrict__ re_raw,
    const float* __restrict__ im_raw,
    std::complex<float>* __restrict__ out,
    size_t n) noexcept
{
    const float* __restrict__ re = std::assume_aligned<kAvx2Align>(re_raw);
    const float* __restrict__ im = std::assume_aligned<kAvx2Align>(im_raw);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vr = _mm256_load_ps(re + i);
        const __m256 vi = _mm256_load_ps(im + i);

        const __m256 lo = _mm256_unpacklo_ps(vr, vi);
        const __m256 hi = _mm256_unpackhi_ps(vr, vi);
        const __m256 out0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        const __m256 out1 = _mm256_permute2f128_ps(lo, hi, 0x31);

        float* const out_f = reinterpret_cast<float*>(out + i);
        _mm256_storeu_ps(out_f, out0);
        _mm256_storeu_ps(out_f + 8, out1);
    }

    for (; i < n; ++i) {
        out[i] = std::complex<float>(re[i], im[i]);
    }
}

} // namespace

void execute_avx2_radix2_dit(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bit_rev,
    float* re,
    float* im,
    const float* tw_re,
    const float* tw_im,
    const uint32_t* stage_tw_offset,
    size_t n) noexcept
{
    aos_to_soa_bitrev(in, bit_rev, re, im, n);

    const unsigned log2_n = static_cast<unsigned>(std::countr_zero(n));
    stage_half1(re, im, n);

    if (log2_n >= 2U) {
        stage_half2(re, im, n);
    }
    if (log2_n >= 3U) {
        const size_t offset2 = static_cast<size_t>(stage_tw_offset[2]);
        stage_half4(re, im, tw_re + offset2, tw_im + offset2, n);
    }
    for (unsigned stage = 3U; stage < log2_n; ++stage) {
        const size_t half = size_t{1} << stage;
        const size_t offset = static_cast<size_t>(stage_tw_offset[stage]);
        stage_half8_plus(re, im, tw_re + offset, tw_im + offset, n, half);
    }

    soa_to_aos(re, im, out, n);
}

#else

void execute_avx2_radix2_dit(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bit_rev,
    float* re,
    float* im,
    const float* tw_re,
    const float* tw_im,
    const uint32_t* stage_tw_offset,
    size_t n) noexcept
{
    (void)in;
    (void)out;
    (void)bit_rev;
    (void)re;
    (void)im;
    (void)tw_re;
    (void)tw_im;
    (void)stage_tw_offset;
    (void)n;
}

#endif

} // namespace sdr::dsp::detail
