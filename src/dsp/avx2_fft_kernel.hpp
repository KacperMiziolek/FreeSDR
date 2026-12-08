#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>

namespace sdr::dsp::detail {

/// Private ABI boundary to the -mavx2 -mfma isolated radix-2 DIT FFT kernel.
///
/// Preconditions enforced by Avx2Fft::execute():
/// - n is a power of two in [2, 65536]
/// - in != nullptr, out != nullptr, non-overlapping
/// - re, im have size >= n and are 32-byte aligned
/// - tw_re, tw_im have stage-padded twiddles where stage >= 2 is 16B-aligned
///   and stage >= 3 is 32B-aligned via stage_tw_offset[stage]
void execute_avx2_radix2_dit(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bit_rev,
    float* re,
    float* im,
    const float* tw_re,
    const float* tw_im,
    const uint32_t* stage_tw_offset,
    size_t n) noexcept;

} // namespace sdr::dsp::detail
