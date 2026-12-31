// The data of a plan: what the kernels (kernels-inl.h) execute. Everything
// here is constant once the plan is made, so that several threads can use it.
//
// How a transform is done
// -----------------------
// A transform of several dimensions is a sequence of passes, one for each
// dimension; a pass transforms all lines of the data along that dimension.
//
// The basic operation transforms several lines at once, one in each lane of
// the SIMD vectors (LaneFft). Its data is an array of n "vector pairs": the
// real parts of element i of all lines, then their imaginary parts. In this
// form every step of the FFT is the same for all lanes, so there is nothing
// to shuffle.
//
// A long line, or one that is alone, is transformed by itself (SingleFft):
// split into n = n1 * n2, it becomes transforms of n2 lines of length n1 and
// of n1 lines of length n2, which use the lanes again.
//
// Real transforms do the last dimension with a RealPass, which uses the same
// transforms of lines, and the others with a Transform of the complex numbers.
//
// Only forward transforms are implemented. Swapping the real and imaginary
// parts of the input and of the output gives the backward transform.
#ifndef HWYFFT_SRC_PLAN_H_
#define HWYFFT_SRC_PLAN_H_

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "src/memory.h"

namespace hwyfft {

// Lengths whose prime factors are at most this use the direct kernels, all
// others Rader's or Bluestein's algorithm.
constexpr size_t kMaxDirectPrime = 31;

// One pass of the Stockham algorithm, decimation in frequency: `s`
// interleaved transforms of length radix * m become s * radix ones of length
// m.
template <typename T>
struct Stage {
  size_t radix;
  size_t m;
  size_t s;
  // Interleaved exp(-2 pi i p j / (radix * m)) for p = 0..m-1 and, for each
  // p, j = 1..radix-1.
  AlignedArray<T> twiddles;
  // Odd radix r, h = (r - 1) / 2: cos(2 pi j k / r), sin(2 pi j k / r) for
  // k = 1..h and, for each k, j = 1..h.
  AlignedArray<T> roots;
};

// Forward transforms of length n, one in each lane.
template <typename T>
struct LaneFft {
  size_t n = 0;
  // Length of each of the two work arrays, in vector pairs.
  size_t work_length = 0;

  std::vector<Stage<T>> stages;

  // Bluestein's algorithm if `convolution` is not null; then `stages` is
  // empty. With c[k] = exp(-pi i k^2 / n):
  //   X[k] = c[k] * sum_j (x[j] c[j]) conj(c[k - j]),
  // a convolution, computed by transforms of the length convolution->n.
  std::unique_ptr<LaneFft> convolution;
  AlignedArray<T> chirp;     // interleaved c[k], k < n
  AlignedArray<T> spectrum;  // transform of conj(c), divided by its length

  // Rader's algorithm if `order` is not empty, for primes n. With a generator
  // g of the multiplicative group modulo n and w = exp(-2 pi i / n),
  //   X[g^-q] = x[0] + sum_r x[g^r] w^(g^-(q - r)),
  // a cyclic convolution of the length n - 1 = convolution->n. `order` has g^r
  // mod n; `spectrum` is the transform of w^(g^-r), divided by its length.
  std::vector<uint32_t> order;
};

// The size of an array of n complex numbers in the scratch of a SingleFft, in
// units of T: rounded up so that what follows is aligned for vectors.
constexpr size_t PaddedSize(size_t n, size_t lanes) {
  return (2 * n + 2 * lanes - 1) / (2 * lanes) * (2 * lanes);
}

// Forward transform of one line of length n.
template <typename T>
struct SingleFft {
  size_t n = 0;
  // Scratch, in units of T.
  size_t work_size = 0;

  // n = n1 * n2, unless `convolution` is not null.
  std::shared_ptr<const LaneFft<T>> columns;  // of length n1
  std::shared_ptr<const LaneFft<T>> rows;     // of length n2
  // exp(-2 pi i j k / n) for columns j < n2 and k < n1, as vector pairs: for
  // each block of adjacent columns, for each k.
  AlignedArray<T> twiddles;
  // The rows are kept as blocks of vector pairs, one row in each lane; this is
  // the distance of the blocks, in vector pairs.
  size_t row_stride = 0;

  // Bluestein's algorithm, as in LaneFft.
  std::unique_ptr<SingleFft> convolution;
  AlignedArray<T> chirp;
  AlignedArray<T> spectrum;
};

// A loop over `n` positions, with the steps in the input and in the output.
// All steps are in complex numbers.
struct Loop {
  size_t n = 1;
  ptrdiff_t in = 0;
  ptrdiff_t out = 0;
};

// Transforms all lines along one dimension.
template <typename T>
struct Pass {
  Loop line;                // along the line
  Loop lanes;               // over the lines that are transformed together
  std::vector<Loop> outer;  // over everything else
  // One of these may be null if it is not needed.
  std::shared_ptr<const LaneFft<T>> lane_fft;
  std::shared_ptr<const SingleFft<T>> single_fft;
  // Blocks of at most this many lines are transformed one by one.
  size_t max_single = 0;
  // For long lines. If not 0, so many lines at a time are copied to the
  // scratch, where their elements are adjacent, and back. Transforming them one
  // by one where they are would load every cache line once for each line that
  // has a part of it.
  size_t buffer_lines = 0;
  size_t buffer_step = 0;  // from line to line, in complex numbers
};

template <typename T>
struct Transform {
  bool backward = false;
  // The first pass reads the input, all others work in the output.
  std::vector<Pass<T>> passes;
  size_t work_size = 0;  // in units of T
};

// Transforms between real lines of length n and the first n / 2 + 1 numbers of
// their spectra; the others are the conjugates of these.
//
// Even n: elements 2 j and 2 j + 1 are the real and imaginary parts of a
// complex line of length n / 2, from whose transform Z the spectrum is
//   X[k] = (Z[k] + conj(Z[n/2-k])) / 2 - i w^k (Z[k] - conj(Z[n/2-k])) / 2
// with w = exp(-2 pi i / n), and the other way round. Odd n: a complex
// transform of length n.
//
// All steps here are in units of T: twice the usual ones for complex numbers.
template <typename T>
struct RealPass {
  bool to_real = false;  // c2r
  Loop line;             // n is the length of the real lines
  Loop lanes;
  std::vector<Loop> outer;
  // Of length n / 2 or n; as in Pass.
  std::shared_ptr<const LaneFft<T>> lane_fft;
  std::shared_ptr<const SingleFft<T>> single_fft;
  size_t max_single = 0;
  // Even n: interleaved w^k for k <= n / 4.
  AlignedArray<T> twiddles;
  size_t work_size = 0;  // in units of T
};

// The functions of one SIMD target, chosen when a plan is made.
template <typename T>
struct Kernels {
  size_t lanes;
  void (*execute)(const Transform<T>& transform, const T* in, T* out, T* work);
  void (*execute_real)(const RealPass<T>& pass, const T* in, T* out, T* work);
};

// The kernels of the best target of this CPU, or of the target named by the
// environment variable HWYFFT_TARGET (e.g. SSE4), which is for tests: nullptr
// if that one is not available.
template <typename T>
const Kernels<T>* ChooseKernels();

// Adds the passes for dimensions with the loops `dims` (outermost first),
// each repeated over all others and `batches`. Throws std::bad_alloc.
template <typename T>
Transform<T> MakeTransform(const std::vector<Loop>& dims,
                           const std::vector<Loop>& batches, bool backward,
                           size_t lanes);

// `line`, `batches`: with steps in units of T. Throws std::bad_alloc.
template <typename T>
RealPass<T> MakeRealPass(const Loop& line, const std::vector<Loop>& batches,
                         bool to_real, size_t lanes);

}  // namespace hwyfft

#endif  // HWYFFT_SRC_PLAN_H_
