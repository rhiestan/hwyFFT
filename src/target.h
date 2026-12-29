// Selection of the SIMD target.
#ifndef HWYFFT_SRC_TARGET_H_
#define HWYFFT_SRC_TARGET_H_

#include <stdint.h>

namespace hwyfft {

// The Highway target (HWY_AVX2 etc.) to use, one of the bits in `compiled`:
// the best one of this CPU, or the one named by the environment variable
// HWYFFT_TARGET. 0 if that one is not available.
//
// This does not use Highway's own dispatch, whose choice is global: a program
// may use Highway itself and restrict its targets.
int64_t ChooseTarget(int64_t compiled);

}  // namespace hwyfft

#endif  // HWYFFT_SRC_TARGET_H_
