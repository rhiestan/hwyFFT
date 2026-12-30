/* KissFFT for one type, compiled into this file so that both precisions can
 * be in one program. Exports KISS_BENCH_NAME_plan, _execute and _destroy. */
#define KISS_CAT2(a, b) a##b
#define KISS_CAT(a, b) KISS_CAT2(a, b)
#define KISS_NAME(x) KISS_CAT(KISS_BENCH_NAME, x)
#define kiss_fft_alloc KISS_NAME(_fft_alloc)
#define kiss_fft KISS_NAME(_fft)
#define kiss_fft_stride KISS_NAME(_fft_stride)
#define kiss_fft_cleanup KISS_NAME(_fft_cleanup)
#define kiss_fft_next_fast_size KISS_NAME(_fft_next_fast_size)
#define kiss_fftnd_alloc KISS_NAME(_fftnd_alloc)
#define kiss_fftnd KISS_NAME(_fftnd)

#include "kiss_fft.c"
#include "kiss_fftnd.c"

void* KISS_NAME(_plan)(const int* dims, int rank) {
  return kiss_fftnd_alloc(dims, rank, 0, NULL, NULL);
}

void KISS_NAME(_execute)(void* plan, const void* in, void* out) {
  kiss_fftnd((kiss_fftnd_cfg)plan, (const kiss_fft_cpx*)in, (kiss_fft_cpx*)out);
}

void KISS_NAME(_destroy)(void* plan) { KISS_FFT_FREE(plan); }
