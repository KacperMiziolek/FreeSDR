#include "sdr/dsp/avx2_fft.hpp"
#include "avx2_fft_kernel.hpp"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <cpuid.h>
#endif

namespace sdr::dsp {

namespace {

constexpr uint32_t kBitAvx = 1U << 0U;
constexpr uint32_t kBitAvx2 = 1U << 1U;
constexpr uint32_t kBitFma = 1U << 2U;
constexpr uint32_t kBitOsxsave = 1U << 3U;
constexpr uint32_t kBitXgetbvYmm = 1U << 4U;
constexpr uint32_t kOverrideActiveBit = 1U << 31U;

std::atomic<uint32_t> g_avx2_override_state{0U};
static_assert(std::atomic<uint32_t>::is_always_lock_free);

[[nodiscard]] uint32_t pack_support_info(Avx2SupportInfo info) noexcept {
    uint32_t bits = kOverrideActiveBit;
    if (info.cpuid_avx) bits |= kBitAvx;
    if (info.cpuid_avx2) bits |= kBitAvx2;
    if (info.cpuid_fma) bits |= kBitFma;
    if (info.cpuid_osxsave) bits |= kBitOsxsave;
    if (info.xgetbv_xmm_ymm) bits |= kBitXgetbvYmm;
    return bits;
}

[[nodiscard]] Avx2SupportInfo unpack_support_info(uint32_t state) noexcept {
    Avx2SupportInfo info;
    info.cpuid_avx = (state & kBitAvx) != 0U;
    info.cpuid_avx2 = (state & kBitAvx2) != 0U;
    info.cpuid_fma = (state & kBitFma) != 0U;
    info.cpuid_osxsave = (state & kBitOsxsave) != 0U;
    info.xgetbv_xmm_ymm = (state & kBitXgetbvYmm) != 0U;
    return info;
}

[[nodiscard]] Avx2SupportInfo probe_hardware_avx2_support() noexcept {
    Avx2SupportInfo info;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    const unsigned int max_leaf = __get_cpuid_max(0U, nullptr);
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    if (max_leaf >= 1U && __get_cpuid(1U, &eax, &ebx, &ecx, &edx) != 0) {
        info.cpuid_fma = (ecx & (1U << 12U)) != 0U;
        info.cpuid_osxsave = (ecx & (1U << 27U)) != 0U;
        info.cpuid_avx = (ecx & (1U << 28U)) != 0U;
    }

    // XGETBV is only valid when CPUID.01H:ECX.OSXSAVE[bit 27] == 1;
    // executing it otherwise raises #UD / SIGILL.
    if (info.cpuid_osxsave) {
        unsigned int xcr0_eax = 0;
        unsigned int xcr0_edx = 0;
        asm volatile("xgetbv" : "=a"(xcr0_eax), "=d"(xcr0_edx) : "c"(0U));
        (void)xcr0_edx;
        info.xgetbv_xmm_ymm = (xcr0_eax & 0x6U) == 0x6U;
    }

    if (max_leaf >= 7U && __get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx) != 0) {
        info.cpuid_avx2 = (ebx & (1U << 5U)) != 0U;
    }
#endif
    return info;
}

[[nodiscard]] std::string format_unsupported_avx2_message(const Avx2SupportInfo& info) {
    std::ostringstream ss;
    ss << "Avx2Fft: host CPU/OS lacks required AVX2/FMA support ("
       << "cpuid_avx=" << (info.cpuid_avx ? 1 : 0)
       << ", cpuid_avx2=" << (info.cpuid_avx2 ? 1 : 0)
       << ", cpuid_fma=" << (info.cpuid_fma ? 1 : 0)
       << ", cpuid_osxsave=" << (info.cpuid_osxsave ? 1 : 0)
       << ", xgetbv_xmm_ymm=" << (info.xgetbv_xmm_ymm ? 1 : 0)
       << ").";
    return ss.str();
}

} // namespace

Avx2SupportInfo query_avx2_support() noexcept {
    const uint32_t state = g_avx2_override_state.load(std::memory_order_acquire);
    if ((state & kOverrideActiveBit) != 0U) {
        return unpack_support_info(state);
    }
    return probe_hardware_avx2_support();
}

bool is_avx2_supported() noexcept {
    return query_avx2_support().is_supported();
}

ScopedAvx2SupportOverride::ScopedAvx2SupportOverride(Avx2SupportInfo override_info) noexcept
    : prev_state_(g_avx2_override_state.exchange(
          pack_support_info(override_info),
          std::memory_order_acq_rel)) {}

ScopedAvx2SupportOverride::~ScopedAvx2SupportOverride() {
    g_avx2_override_state.store(prev_state_, std::memory_order_release);
}

Avx2Fft::Avx2Fft(size_t initial_fft_size) {
    if (initial_fft_size > 0) {
        init(initial_fft_size);
    }
}

void Avx2Fft::init(size_t fft_size) {
    if (fft_size == 0 || fft_size > kMaxFftSize || !std::has_single_bit(fft_size)) {
        throw std::invalid_argument(
            "Avx2Fft::init: fft_size must be a power of two in [1, 65536].");
    }

    const Avx2SupportInfo support = query_avx2_support();
    if (!support.is_supported()) {
        throw std::runtime_error(format_unsupported_avx2_message(support));
    }

    if (fft_size == fft_size_ && work_re_.size() == fft_size && work_im_.size() == fft_size) {
        return;
    }

    // Prepare all tables and 32-byte aligned SoA buffers in temporaries for strong exception safety.
    std::vector<uint32_t> next_bit_rev(fft_size, 0U);
    const unsigned log2_n = static_cast<unsigned>(std::countr_zero(fft_size));
    for (size_t i = 1; i < fft_size; ++i) {
        next_bit_rev[i] = (next_bit_rev[i >> 1U] >> 1U) |
                          ((static_cast<uint32_t>(i) & 1U) << (log2_n - 1U));
    }

    std::array<uint32_t, 16> next_stage_tw_offset{};
    size_t twiddle_count = 0;
    for (unsigned stage = 0; stage < log2_n; ++stage) {
        const size_t half = size_t{1} << stage;
        if (stage == 0U) {
            next_stage_tw_offset[stage] = 0U;
        } else if (stage == 1U) {
            next_stage_tw_offset[stage] = 0U;
            twiddle_count = 2U;
        } else if (stage == 2U) {
            // Pad [2..3] so stage 2 (half=4) starts at offset 4 (16-byte aligned for _mm_load_ps).
            next_stage_tw_offset[stage] = 4U;
            twiddle_count = 8U;
        } else {
            // For stage >= 3 (half >= 8), twiddle_count == half (multiple of 8 floats = 32B aligned).
            next_stage_tw_offset[stage] = static_cast<uint32_t>(twiddle_count);
            twiddle_count += half;
        }
    }

    AlignedFloatBuffer next_tw_re;
    AlignedFloatBuffer next_tw_im;
    next_tw_re.allocate(twiddle_count);
    next_tw_im.allocate(twiddle_count);

    if (twiddle_count > 0) {
        float* tw_re_ptr = next_tw_re.data();
        float* tw_im_ptr = next_tw_im.data();

        for (unsigned stage = 1U; stage < log2_n; ++stage) {
            const size_t half = size_t{1} << stage;
            const size_t len = half << 1U;
            const size_t offset = static_cast<size_t>(next_stage_tw_offset[stage]);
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
    stage_tw_offset_ = next_stage_tw_offset;
    twiddles_re_ = std::move(next_tw_re);
    twiddles_im_ = std::move(next_tw_im);
    work_re_ = std::move(next_work_re);
    work_im_ = std::move(next_work_im);
    fft_size_ = fft_size;
}

void Avx2Fft::execute(const std::complex<float>* in, std::complex<float>* out) {
    if (fft_size_ == 0) {
        throw std::logic_error("Avx2Fft::execute: engine is not initialized.");
    }
    if (in == nullptr || out == nullptr) {
        throw std::invalid_argument(
            "Avx2Fft::execute: null input or output buffer.");
    }

    const auto in_addr = reinterpret_cast<std::uintptr_t>(in);
    const auto out_addr = reinterpret_cast<std::uintptr_t>(out);
    const std::uintptr_t byte_len =
        static_cast<std::uintptr_t>(fft_size_) * sizeof(std::complex<float>);
    const std::uintptr_t addr_dist =
        (in_addr >= out_addr) ? (in_addr - out_addr) : (out_addr - in_addr);
    if (addr_dist < byte_len) {
        throw std::invalid_argument(
            "Avx2Fft::execute: input and output buffers must not overlap.");
    }

    if (fft_size_ == 1) {
        out[0] = in[0];
        return;
    }

    detail::execute_avx2_radix2_dit(
        in,
        out,
        bit_rev_.data(),
        work_re_.data(),
        work_im_.data(),
        twiddles_re_.data(),
        twiddles_im_.data(),
        stage_tw_offset_.data(),
        fft_size_);
}

std::string Avx2Fft::name() const noexcept {
    return "AVX2 + FMA Radix-2 DIT (SoA)";
}

size_t Avx2Fft::auxiliary_memory_bytes() const noexcept {
    if (fft_size_ == 0) {
        return 0;
    }
    return bit_rev_.size() * sizeof(uint32_t)
         + twiddles_re_.bytes() + twiddles_im_.bytes()
         + work_re_.bytes() + work_im_.bytes();
}

} // namespace sdr::dsp
