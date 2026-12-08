#ifndef FFTW3_H
#define FFTW3_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Single-precision complex type: binary compatible with std::complex<float> and float[2] */
typedef float fftwf_complex[2];

/* Opaque plan handle */
struct fftwf_plan_s;
typedef struct fftwf_plan_s *fftwf_plan;

/* Direction flags */
#define FFTW_FORWARD (-1)
#define FFTW_BACKWARD (+1)

/* Planning flags */
#define FFTW_MEASURE (0U)
#define FFTW_DESTROY_INPUT (1U << 0)
#define FFTW_UNALIGNED (1U << 1)
#define FFTW_CONSERVE_MEMORY (1U << 2)
#define FFTW_EXHAUSTIVE (1U << 3)
#define FFTW_PRESERVE_INPUT (1U << 4)
#define FFTW_PATIENT (1U << 5)
#define FFTW_ESTIMATE (1U << 6)
#define FFTW_WISDOM_ONLY (1U << 21)

/* Core single-precision API */
fftwf_plan fftwf_plan_dft_1d(int n, fftwf_complex *in, fftwf_complex *out, int sign, unsigned flags);
void fftwf_execute(const fftwf_plan p);
void fftwf_execute_dft(const fftwf_plan p, fftwf_complex *in, fftwf_complex *out);
void fftwf_destroy_plan(fftwf_plan p);

/* Memory management */
void *fftwf_malloc(size_t n);
void fftwf_free(void *p);
void fftwf_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* FFTW3_H */
