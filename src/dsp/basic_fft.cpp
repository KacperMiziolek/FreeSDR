#include "sdr/dsp/basic_fft.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace sdr::dsp {

BasicFft::BasicFft(size_t initial_fft_size) {
    if (initial_fft_size > 0) {
        init(initial_fft_size);
    }
}

void BasicFft::init(size_t fft_size) {
    if (fft_size == 0 || fft_size > kMaxFftSize || !std::has_single_bit(fft_size)) {
        throw std::invalid_argument(
            "BasicFft::init requires a power-of-two FFT size in [1, 65536].");
    }
    fft_size_ = fft_size;
}

void BasicFft::execute(const std::complex<float>* in, std::complex<float>* out) {
    if (fft_size_ == 0) {
        throw std::logic_error("BasicFft::execute called before init().");
    }
    if (in == nullptr || out == nullptr) {
        throw std::invalid_argument("BasicFft::execute requires non-null input and output buffers.");
    }

    // Reject identical or partially overlapping buffers [in, in + N) and [out, out + N)
    // using uintptr_t distance to avoid pointer-ordering UB and size overflow.
    const auto in_addr = reinterpret_cast<std::uintptr_t>(in);
    const auto out_addr = reinterpret_cast<std::uintptr_t>(out);
    const std::uintptr_t byte_len =
        static_cast<std::uintptr_t>(fft_size_) * sizeof(std::complex<float>);
    const std::uintptr_t addr_dist =
        (in_addr >= out_addr) ? (in_addr - out_addr) : (out_addr - in_addr);
    if (addr_dist < byte_len) {
        throw std::invalid_argument(
            "BasicFft::execute requires non-overlapping input and output buffers.");
    }

    if (fft_size_ == 1) {
        out[0] = in[0];
        return;
    }

    // Copy to out first so input remains unmodified on out-of-place execution.
    std::copy_n(in, fft_size_, out);

    // Bit-reversal permutation groups decimated samples for bottom-up DIT stages.
    for (size_t i = 1, j = 0; i < fft_size_; ++i) {
        size_t bit = fft_size_ >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(out[i], out[j]);
        }
    }

    constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
    for (size_t len = 2; len <= fft_size_; len <<= 1) {
        const size_t half_len = len >> 1;
        const double base_angle = -kTwoPi / static_cast<double>(len);

        for (size_t block_start = 0; block_start < fft_size_; block_start += len) {
            for (size_t j = 0; j < half_len; ++j) {
                // Evaluate angle and trig in double before casting to float to avoid phase drift.
                const double angle = base_angle * static_cast<double>(j);
                const float wr = static_cast<float>(std::cos(angle));
                const float wi = static_cast<float>(std::sin(angle));

                const size_t even_idx = block_start + j;
                const size_t odd_idx = even_idx + half_len;

                const float ur = out[even_idx].real();
                const float ui = out[even_idx].imag();
                const float tr = out[odd_idx].real();
                const float ti = out[odd_idx].imag();

                const float vr = tr * wr - ti * wi;
                const float vi = tr * wi + ti * wr;

                out[even_idx] = std::complex<float>(ur + vr, ui + vi);
                out[odd_idx] = std::complex<float>(ur - vr, ui - vi);
            }
        }
    }
}

std::string BasicFft::name() const noexcept {
    return "Basic Radix-2 DIT (Scalar)";
}

size_t BasicFft::auxiliary_memory_bytes() const noexcept {
    return 0;
}

} // namespace sdr::dsp
