// Discrete Fourier transforms by the definition, in double-double arithmetic.
#ifndef HWYFFT_TESTS_REFERENCE_REFERENCE_H_
#define HWYFFT_TESTS_REFERENCE_REFERENCE_H_

#include <stddef.h>

#include "double_double.h"

// Replaces the n numbers x[j * step] by their forward transform.
void DirectDft(ComplexDD* x, size_t n, size_t step);

// The numbers `frequencies` of the forward transform of the n complex numbers
// x (interleaved).
template <typename T>
void DirectOutputs(const T* x, size_t n, const size_t* frequencies,
                   size_t count, ComplexDD* outputs);

#endif  // HWYFFT_TESTS_REFERENCE_REFERENCE_H_
