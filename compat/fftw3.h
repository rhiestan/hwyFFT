/*
 * hwyFFT's compatibility header: the FFTW3 names for hwyFFT's interface.
 *
 * Every name is a macro without arguments, so that it also works where a
 * program builds the names itself (fftw_##x). No fftw_ symbol is declared or
 * needed: the program calls hwyfft_ and hwyfftf_ functions and can be linked
 * together with a library that defines the FFTW ones.
 *
 * Only what hwyfft/hwyfft.h provides is available. There is no wisdom and
 * there are no threads; forget_wisdom and cleanup exist and do nothing.
 *
 * Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.
 */
#ifndef HWYFFT_COMPAT_FFTW3_H_
#define HWYFFT_COMPAT_FFTW3_H_

#if defined(FFTW_FORWARD)
#error "Another fftw3.h has been included before the one of hwyFFT"
#endif

#include <hwyfft/hwyfft.h>

/* Constants */
#define FFTW_FORWARD HWYFFT_FORWARD
#define FFTW_BACKWARD HWYFFT_BACKWARD
#define FFTW_MEASURE HWYFFT_MEASURE
#define FFTW_DESTROY_INPUT HWYFFT_DESTROY_INPUT
#define FFTW_UNALIGNED HWYFFT_UNALIGNED
#define FFTW_CONSERVE_MEMORY HWYFFT_CONSERVE_MEMORY
#define FFTW_EXHAUSTIVE HWYFFT_EXHAUSTIVE
#define FFTW_PRESERVE_INPUT HWYFFT_PRESERVE_INPUT
#define FFTW_PATIENT HWYFFT_PATIENT
#define FFTW_ESTIMATE HWYFFT_ESTIMATE
#define FFTW_WISDOM_ONLY HWYFFT_WISDOM_ONLY

/* Plans keep no global state, so there is nothing to forget or clean up. */
#ifdef __cplusplus
inline void hwyfft_compat_nothing() {}
#else
static __inline void hwyfft_compat_nothing(void) {}
#endif

/* double */
#define fftw_complex hwyfft_complex
#define fftw_plan hwyfft_plan
#define fftw_plan_many_dft hwyfft_plan_many_dft
#define fftw_plan_dft_1d hwyfft_plan_dft_1d
#define fftw_plan_dft_2d hwyfft_plan_dft_2d
#define fftw_plan_many_dft_r2c hwyfft_plan_many_dft_r2c
#define fftw_plan_dft_r2c_1d hwyfft_plan_dft_r2c_1d
#define fftw_plan_dft_r2c_2d hwyfft_plan_dft_r2c_2d
#define fftw_plan_many_dft_c2r hwyfft_plan_many_dft_c2r
#define fftw_plan_dft_c2r_1d hwyfft_plan_dft_c2r_1d
#define fftw_plan_dft_c2r_2d hwyfft_plan_dft_c2r_2d
#define fftw_execute hwyfft_execute
#define fftw_execute_dft hwyfft_execute_dft
#define fftw_execute_dft_r2c hwyfft_execute_dft_r2c
#define fftw_execute_dft_c2r hwyfft_execute_dft_c2r
#define fftw_destroy_plan hwyfft_destroy_plan
#define fftw_malloc hwyfft_malloc
#define fftw_alloc_real hwyfft_alloc_real
#define fftw_alloc_complex hwyfft_alloc_complex
#define fftw_free hwyfft_free
#define fftw_forget_wisdom hwyfft_compat_nothing
#define fftw_cleanup hwyfft_compat_nothing

/* float */
#define fftwf_complex hwyfftf_complex
#define fftwf_plan hwyfftf_plan
#define fftwf_plan_many_dft hwyfftf_plan_many_dft
#define fftwf_plan_dft_1d hwyfftf_plan_dft_1d
#define fftwf_plan_dft_2d hwyfftf_plan_dft_2d
#define fftwf_plan_many_dft_r2c hwyfftf_plan_many_dft_r2c
#define fftwf_plan_dft_r2c_1d hwyfftf_plan_dft_r2c_1d
#define fftwf_plan_dft_r2c_2d hwyfftf_plan_dft_r2c_2d
#define fftwf_plan_many_dft_c2r hwyfftf_plan_many_dft_c2r
#define fftwf_plan_dft_c2r_1d hwyfftf_plan_dft_c2r_1d
#define fftwf_plan_dft_c2r_2d hwyfftf_plan_dft_c2r_2d
#define fftwf_execute hwyfftf_execute
#define fftwf_execute_dft hwyfftf_execute_dft
#define fftwf_execute_dft_r2c hwyfftf_execute_dft_r2c
#define fftwf_execute_dft_c2r hwyfftf_execute_dft_c2r
#define fftwf_destroy_plan hwyfftf_destroy_plan
#define fftwf_malloc hwyfftf_malloc
#define fftwf_alloc_real hwyfftf_alloc_real
#define fftwf_alloc_complex hwyfftf_alloc_complex
#define fftwf_free hwyfftf_free
#define fftwf_forget_wisdom hwyfft_compat_nothing
#define fftwf_cleanup hwyfft_compat_nothing

#endif /* HWYFFT_COMPAT_FFTW3_H_ */
