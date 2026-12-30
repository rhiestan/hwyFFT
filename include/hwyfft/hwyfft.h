/*
 * hwyFFT - fast Fourier transforms built on Google Highway.
 *
 * Public C interface. The functions take the same arguments in the same order
 * and have the same meaning as the FFTW3 functions of the corresponding name
 * (as its manual documents them): hwyfft_plan_dft_1d is fftw_plan_dft_1d for
 * double, hwyfftf_plan_dft_1d is fftwf_plan_dft_1d for float. The header
 * fftw3.h of the separate compatibility package maps the FFTW names to these.
 *
 * All transforms are unscaled: forward followed by backward multiplies the
 * data by the number of elements of the transform.
 *
 * Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.
 */
#ifndef HWYFFT_HWYFFT_H_
#define HWYFFT_HWYFFT_H_

#include <stddef.h>

#if defined(_WIN32)
#if defined(HWYFFT_BUILDING) && defined(HWYFFT_SHARED_BUILD)
#define HWYFFT_API __declspec(dllexport)
#else
#define HWYFFT_API
#endif
#else
#define HWYFFT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------ */
/* Constants                                                                */

/* Sign of the exponent of the transform. */
#define HWYFFT_FORWARD (-1)
#define HWYFFT_BACKWARD (+1)

/* Planner flags. Planning always takes the same path and never reads or
 * writes the arrays, so all flags are accepted and only one has an effect:
 * there is no wisdom, so with HWYFFT_WISDOM_ONLY no plan is ever found. */
#define HWYFFT_MEASURE (0U)
#define HWYFFT_DESTROY_INPUT (1U << 0)
#define HWYFFT_UNALIGNED (1U << 1)
#define HWYFFT_CONSERVE_MEMORY (1U << 2)
#define HWYFFT_EXHAUSTIVE (1U << 3)
#define HWYFFT_PRESERVE_INPUT (1U << 4)
#define HWYFFT_PATIENT (1U << 5)
#define HWYFFT_ESTIMATE (1U << 6)
#define HWYFFT_WISDOM_ONLY (1U << 21)

/* ------------------------------------------------------------------------ */
/* Types                                                                    */

/* Complex numbers: arrays of the real and the imaginary part, or C's own
 * complex types where <complex.h> has been included before this header. Both
 * have the layout of std::complex. */
#if !defined(__cplusplus) && defined(_Complex_I) && defined(complex) && \
    !defined(_MSC_VER)
typedef double _Complex hwyfft_complex;
typedef float _Complex hwyfftf_complex;
#else
typedef double hwyfft_complex[2];
typedef float hwyfftf_complex[2];
#endif

typedef struct hwyfft_plan_s* hwyfft_plan;
typedef struct hwyfftf_plan_s* hwyfftf_plan;

/* ------------------------------------------------------------------------ */
/* Functions
 *
 * Plans
 *   Each planning function returns NULL if an argument is invalid or not
 *   supported, or if there is not enough memory. Lengths are at least 1; any
 *   length is supported, and any rank >= 1. The arrays may be NULL when
 *   planning if the plan is only used with the execute_dft functions.
 *
 *   plan_many_dft computes `howmany` transforms of `rank` dimensions with the
 *   lengths n[0..rank-1], in row-major order (the last dimension varies
 *   fastest). Element (j0, .., jr) of transform k is at index
 *     ((j0 * nembed[1] + j1) * nembed[2] + ..) * stride + k * dist
 *   where nembed NULL means n. nembed[0] is not used, dist only if
 *   howmany > 1. howmany = 0 gives a plan that does nothing. Strides and
 *   distances may be negative. If in == out the transform is done in place;
 *   the layouts of input and output may then still differ.
 *
 * Execution
 *   execute_dft and the others apply a plan to other arrays, which must be in
 *   place or out of place like those it was made for. They need no more
 *   alignment than that of the element type. Out of place, the input is
 *   never modified.
 *
 * Threads
 *   All functions may be called from several threads at once, also with the
 *   same plan as long as the output arrays do not overlap; a plan must not be
 *   in use when it is destroyed. The library does not create threads.
 *
 * Memory
 *   Memory from malloc, alloc_real and alloc_complex is aligned for SIMD and
 *   released with free. They return NULL if there is not enough memory.
 *
 * Real transforms
 *   r2c transforms real input forward, c2r is the backward transform to real
 *   output. Of the last dimension, with n numbers, the complex array only has
 *   the first n / 2 + 1; the others are the complex conjugates of these. n is
 *   always the size of the real array. Strides, distances and nembed are in
 *   units of the elements of the array that they are for.
 *
 *   In place, the real array needs lines of 2 * (n / 2 + 1) numbers, and that
 *   is also what nembed NULL means then for its last dimension. c2r ignores
 *   the imaginary parts that are zero for the spectrum of a real line. Like
 *   all other transforms, c2r preserves its input when it is out of place,
 *   with any number of dimensions.
 */

/* Declares the interface for one precision; X is the prefix, R the real
 * type. */
#define HWYFFT_DECLARE_API(X, R)                                              \
  HWYFFT_API X##_plan X##_plan_many_dft(                                      \
      int rank, const int* n, int howmany, X##_complex* in,                   \
      const int* inembed, int istride, int idist, X##_complex* out,           \
      const int* onembed, int ostride, int odist, int sign, unsigned flags);  \
  HWYFFT_API X##_plan X##_plan_dft_1d(                                        \
      int n, X##_complex* in, X##_complex* out, int sign, unsigned flags);    \
  HWYFFT_API X##_plan X##_plan_dft_2d(int n0, int n1, X##_complex* in,        \
                                      X##_complex* out, int sign,             \
                                      unsigned flags);                        \
                                                                              \
  HWYFFT_API X##_plan X##_plan_many_dft_r2c(                                  \
      int rank, const int* n, int howmany, R* in, const int* inembed,         \
      int istride, int idist, X##_complex* out, const int* onembed,           \
      int ostride, int odist, unsigned flags);                                \
  HWYFFT_API X##_plan X##_plan_dft_r2c_1d(int n, R* in, X##_complex* out,     \
                                          unsigned flags);                    \
  HWYFFT_API X##_plan X##_plan_dft_r2c_2d(int n0, int n1, R* in,              \
                                          X##_complex* out, unsigned flags);  \
  HWYFFT_API X##_plan X##_plan_many_dft_c2r(                                  \
      int rank, const int* n, int howmany, X##_complex* in,                   \
      const int* inembed, int istride, int idist, R* out, const int* onembed, \
      int ostride, int odist, unsigned flags);                                \
  HWYFFT_API X##_plan X##_plan_dft_c2r_1d(int n, X##_complex* in, R* out,     \
                                          unsigned flags);                    \
  HWYFFT_API X##_plan X##_plan_dft_c2r_2d(int n0, int n1, X##_complex* in,    \
                                          R* out, unsigned flags);            \
                                                                              \
  HWYFFT_API void X##_execute(const X##_plan plan);                           \
  HWYFFT_API void X##_execute_dft(const X##_plan plan, X##_complex* in,       \
                                  X##_complex* out);                          \
  HWYFFT_API void X##_execute_dft_r2c(const X##_plan plan, R* in,             \
                                      X##_complex* out);                      \
  HWYFFT_API void X##_execute_dft_c2r(const X##_plan plan, X##_complex* in,   \
                                      R* out);                                \
  /* Does nothing for NULL. */                                                \
  HWYFFT_API void X##_destroy_plan(X##_plan plan);                            \
                                                                              \
  /* n bytes, n reals, n complex numbers. free(NULL) does nothing. */         \
  HWYFFT_API void* X##_malloc(size_t n);                                      \
  HWYFFT_API R* X##_alloc_real(size_t n);                                     \
  HWYFFT_API X##_complex* X##_alloc_complex(size_t n);                        \
  HWYFFT_API void X##_free(void* p)

HWYFFT_DECLARE_API(hwyfft, double);
HWYFFT_DECLARE_API(hwyfftf, float);

#undef HWYFFT_DECLARE_API

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HWYFFT_HWYFFT_H_ */
