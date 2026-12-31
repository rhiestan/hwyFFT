// The transforms for one SIMD target; see plan.h for how they fit together.
// Included once per target by kernels_f32.cc and kernels_f64.cc.
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <utility>

#include "hwy/highway.h"
#include "src/plan.h"

// clang-format off
#if defined(HWYFFT_SRC_KERNELS_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYFFT_SRC_KERNELS_INL_H_
#undef HWYFFT_SRC_KERNELS_INL_H_
#else
#define HWYFFT_SRC_KERNELS_INL_H_
#endif
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwyfft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ---------------------------------------------------------------------------
// Vectors of complex numbers

// Assigns whole vectors. MSVC copies structs, also those of Highway, in parts
// of 16 bytes; loading them as one vector then has to wait for the parts, which
// made everything several times slower.
template <class V>
HWY_INLINE void Assign(const V& from, V& to) {
#if HWY_COMPILER_MSVC && !HWY_COMPILER_CLANGCL && HWY_TARGET <= HWY_SSE2
  to.raw = from.raw;
#else
  to = from;
#endif
}

// The same for reading elements of arrays, as function arguments for example.
template <class V>
HWY_INLINE V Copy(const V& from) {
  V to;
  Assign(from, to);
  return to;
}

// The constructors are not left to the compiler: those that it generates are
// not compiled for the SIMD target, and then cannot inline Highway's.
template <class D>
struct Complex {
  HWY_INLINE Complex() {}  // uninitialized
  HWY_INLINE Complex(const hn::Vec<D>& real, const hn::Vec<D>& imag) {
    Assign(real, re);
    Assign(imag, im);
  }
  HWY_INLINE Complex(const Complex& other) {
    Assign(other.re, re);
    Assign(other.im, im);
  }
  HWY_INLINE Complex& operator=(const Complex& other) {
    Assign(other.re, re);
    Assign(other.im, im);
    return *this;
  }

  hn::Vec<D> re, im;
};

// Vector pair i of a work array.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE Complex<D> LoadPair(D d, const T* HWY_RESTRICT x, size_t i) {
  const size_t lanes = hn::Lanes(d);
  return {hn::Load(d, x + 2 * i * lanes), hn::Load(d, x + (2 * i + 1) * lanes)};
}

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void StorePair(D d, Complex<D> v, T* HWY_RESTRICT x, size_t i) {
  const size_t lanes = hn::Lanes(d);
  hn::Store(v.re, d, x + 2 * i * lanes);
  hn::Store(v.im, d, x + (2 * i + 1) * lanes);
}

// The same (interleaved) complex number in all lanes.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE Complex<D> SetPair(D d, const T* z) {
  return {hn::Set(d, z[0]), hn::Set(d, z[1])};
}

template <class D>
HWY_INLINE Complex<D> Add(D /*d*/, Complex<D> a, Complex<D> b) {
  return {hn::Add(a.re, b.re), hn::Add(a.im, b.im)};
}

template <class D>
HWY_INLINE Complex<D> Sub(D /*d*/, Complex<D> a, Complex<D> b) {
  return {hn::Sub(a.re, b.re), hn::Sub(a.im, b.im)};
}

template <class D>
HWY_INLINE Complex<D> Mul(D /*d*/, Complex<D> a, Complex<D> b) {
  return {hn::MulSub(a.re, b.re, hn::Mul(a.im, b.im)),
          hn::MulAdd(a.re, b.im, hn::Mul(a.im, b.re))};
}

// a - i b and a + i b.
template <class D>
HWY_INLINE Complex<D> SubI(D /*d*/, Complex<D> a, Complex<D> b) {
  return {hn::Add(a.re, b.im), hn::Sub(a.im, b.re)};
}
template <class D>
HWY_INLINE Complex<D> AddI(D /*d*/, Complex<D> a, Complex<D> b) {
  return {hn::Sub(a.re, b.im), hn::Add(a.im, b.re)};
}

// ---------------------------------------------------------------------------
// Transforms of the length of a radix, in place

template <class D, typename T>
HWY_INLINE void Butterfly2(D d, Complex<D>* HWY_RESTRICT a, const T*) {
  const Complex<D> a0 = a[0];
  a[0] = Add(d, a0, a[1]);
  a[1] = Sub(d, a0, a[1]);
}

template <class D, typename T>
HWY_INLINE void Butterfly4(D d, Complex<D>* HWY_RESTRICT a, const T*) {
  const Complex<D> sum02 = Add(d, a[0], a[2]);
  const Complex<D> dif02 = Sub(d, a[0], a[2]);
  const Complex<D> sum13 = Add(d, a[1], a[3]);
  const Complex<D> dif13 = Sub(d, a[1], a[3]);
  a[0] = Add(d, sum02, sum13);
  a[1] = SubI(d, dif02, dif13);
  a[2] = Sub(d, sum02, sum13);
  a[3] = AddI(d, dif02, dif13);
}

template <class D, typename T>
HWY_INLINE void Butterfly3(D d, Complex<D>* HWY_RESTRICT a,
                           const T* HWY_RESTRICT roots) {
  const auto c = hn::Set(d, roots[0]);
  const auto s = hn::Set(d, roots[1]);
  const Complex<D> a0 = a[0];
  const Complex<D> sum = Add(d, a[1], a[2]);
  const Complex<D> dif = Sub(d, a[1], a[2]);
  const Complex<D> even(hn::MulAdd(c, sum.re, a0.re),
                        hn::MulAdd(c, sum.im, a0.im));
  const Complex<D> odd(hn::Mul(s, dif.re), hn::Mul(s, dif.im));
  a[0] = Add(d, a0, sum);
  a[1] = SubI(d, even, odd);
  a[2] = AddI(d, even, odd);
}

template <class D, typename T>
HWY_INLINE void Butterfly5(D d, Complex<D>* HWY_RESTRICT a,
                           const T* HWY_RESTRICT roots) {
  const auto c1 = hn::Set(d, roots[0]);
  const auto s1 = hn::Set(d, roots[1]);
  const auto c2 = hn::Set(d, roots[2]);
  const auto s2 = hn::Set(d, roots[3]);
  const Complex<D> a0 = a[0];
  const Complex<D> sum1 = Add(d, a[1], a[4]);
  const Complex<D> dif1 = Sub(d, a[1], a[4]);
  const Complex<D> sum2 = Add(d, a[2], a[3]);
  const Complex<D> dif2 = Sub(d, a[2], a[3]);
  const Complex<D> even1(
      hn::MulAdd(c2, sum2.re, hn::MulAdd(c1, sum1.re, a0.re)),
      hn::MulAdd(c2, sum2.im, hn::MulAdd(c1, sum1.im, a0.im)));
  const Complex<D> even2(
      hn::MulAdd(c1, sum2.re, hn::MulAdd(c2, sum1.re, a0.re)),
      hn::MulAdd(c1, sum2.im, hn::MulAdd(c2, sum1.im, a0.im)));
  const Complex<D> odd1(hn::MulAdd(s2, dif2.re, hn::Mul(s1, dif1.re)),
                        hn::MulAdd(s2, dif2.im, hn::Mul(s1, dif1.im)));
  const Complex<D> odd2(hn::NegMulAdd(s1, dif2.re, hn::Mul(s2, dif1.re)),
                        hn::NegMulAdd(s1, dif2.im, hn::Mul(s2, dif1.im)));
  a[0] = Add(d, a0, Add(d, sum1, sum2));
  a[1] = SubI(d, even1, odd1);
  a[2] = SubI(d, even2, odd2);
  a[3] = AddI(d, even2, odd2);
  a[4] = AddI(d, even1, odd1);
}

// Any odd radix, by the definition, but with inputs j and radix - j combined.
// `roots` is Stage::roots.
template <class D, typename T>
HWY_INLINE void ButterflyOdd(D d, size_t radix, Complex<D>* HWY_RESTRICT a,
                             const T* HWY_RESTRICT roots) {
  const size_t half = (radix - 1) / 2;
  Complex<D> sum[(kMaxDirectPrime + 1) / 2];
  Complex<D> dif[(kMaxDirectPrime + 1) / 2];
  const Complex<D> a0 = a[0];
  Complex<D> total = a0;
  for (size_t j = 1; j <= half; ++j) {
    sum[j] = Add(d, a[j], a[radix - j]);
    dif[j] = Sub(d, a[j], a[radix - j]);
    total = Add(d, total, sum[j]);
  }
  a[0] = total;
  for (size_t k = 1; k <= half; ++k) {
    Complex<D> even = a0;
    Complex<D> odd = {hn::Zero(d), hn::Zero(d)};
    for (size_t j = 1; j <= half; ++j, roots += 2) {
      const auto c = hn::Set(d, roots[0]);
      const auto s = hn::Set(d, roots[1]);
      even.re = hn::MulAdd(c, Copy(sum[j].re), even.re);
      even.im = hn::MulAdd(c, Copy(sum[j].im), even.im);
      odd.re = hn::MulAdd(s, Copy(dif[j].re), odd.re);
      odd.im = hn::MulAdd(s, Copy(dif[j].im), odd.im);
    }
    a[k] = SubI(d, even, odd);
    a[radix - k] = AddI(d, even, odd);
  }
}

template <size_t kRadix, class D, typename T>
HWY_INLINE void Butterfly(D d, size_t radix, Complex<D>* HWY_RESTRICT a,
                          const T* HWY_RESTRICT roots) {
  if constexpr (kRadix == 2) {
    Butterfly2(d, a, roots);
  } else if constexpr (kRadix == 3) {
    Butterfly3(d, a, roots);
  } else if constexpr (kRadix == 4) {
    Butterfly4(d, a, roots);
  } else if constexpr (kRadix == 5) {
    Butterfly5(d, a, roots);
  } else {
    // The constant lets the compiler unroll the loops.
    ButterflyOdd(d, kRadix != 0 ? kRadix : radix, a, roots);
  }
}

// ---------------------------------------------------------------------------
// LaneFft

// One Stockham pass from x to y. kRadix is the radix, or 0 for any odd one.
template <size_t kRadix, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RunStage(D d, const Stage<T>& stage, const T* HWY_RESTRICT x,
                           T* HWY_RESTRICT y) {
  const size_t radix = kRadix != 0 ? kRadix : stage.radix;
  const size_t m = stage.m;
  const size_t s = stage.s;
  const T* HWY_RESTRICT roots = stage.roots.data();
  Complex<D> a[kRadix != 0 ? kRadix : kMaxDirectPrime];

  // p = 0: all twiddle factors are 1.
  for (size_t q = 0; q < s; ++q) {
    for (size_t k = 0; k < radix; ++k) a[k] = LoadPair(d, x, q + s * m * k);
    Butterfly<kRadix>(d, radix, a, roots);
    for (size_t j = 0; j < radix; ++j) StorePair(d, a[j], y, q + s * j);
  }
  for (size_t p = 1; p < m; ++p) {
    const T* HWY_RESTRICT twiddles =
        stage.twiddles.data() + 2 * (radix - 1) * p;
    for (size_t q = 0; q < s; ++q) {
      for (size_t k = 0; k < radix; ++k) {
        a[k] = LoadPair(d, x, q + s * (p + m * k));
      }
      Butterfly<kRadix>(d, radix, a, roots);
      StorePair(d, a[0], y, q + s * radix * p);
      for (size_t j = 1; j < radix; ++j) {
        const Complex<D> w = SetPair(d, twiddles + 2 * (j - 1));
        StorePair(d, Mul(d, a[j], w), y, q + s * (radix * p + j));
      }
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
void RunAnyStage(D d, const Stage<T>& stage, const T* HWY_RESTRICT x,
                 T* HWY_RESTRICT y) {
  switch (stage.radix) {
    case 2:
      return RunStage<2>(d, stage, x, y);
    case 3:
      return RunStage<3>(d, stage, x, y);
    case 4:
      return RunStage<4>(d, stage, x, y);
    case 5:
      return RunStage<5>(d, stage, x, y);
    case 7:
      return RunStage<7>(d, stage, x, y);
    default:
      return RunStage<0>(d, stage, x, y);
  }
}

template <class D, typename T = hn::TFromD<D>>
T* RunLaneFft(D d, const LaneFft<T>& fft, T* x, T* y);

// RunLaneFft for Rader's algorithm.
template <class D, typename T = hn::TFromD<D>>
T* RunRader(D d, const LaneFft<T>& fft, T* x, T* y) {
  const LaneFft<T>& convolution = *fft.convolution;
  const size_t m = convolution.n;
  const uint32_t* HWY_RESTRICT order = fft.order.data();
  const T* HWY_RESTRICT spectrum = fft.spectrum.data();
  const Complex<D> x0 = LoadPair(d, x, 0);
  for (size_t q = 0; q < m; ++q) StorePair(d, LoadPair(d, x, order[q]), y, q);
  T* z = RunLaneFft(d, convolution, y, x);
  // Element 0 is the sum of all inputs but x0. Adding x0 to element 0 of the
  // product adds it to all outputs.
  const Complex<D> sum = LoadPair(d, z, 0);
  const Complex<D> total = Add(d, x0, sum);
  const Complex<D> first = Add(d, Mul(d, sum, SetPair(d, spectrum)), x0);
  StorePair(d, Complex<D>(first.im, first.re), z, 0);
  // Backward: with the real and imaginary parts swapped before and after.
  for (size_t k = 1; k < m; ++k) {
    const Complex<D> v =
        Mul(d, LoadPair(d, z, k), SetPair(d, spectrum + 2 * k));
    StorePair(d, Complex<D>(v.im, v.re), z, k);
  }
  T* other = z == x ? y : x;
  z = RunLaneFft(d, convolution, z, other);
  other = z == x ? y : x;
  StorePair(d, total, other, 0);
  // Output q is element g^-q, which is input (m - q) mod m.
  for (size_t q = 0; q < m; ++q) {
    const Complex<D> v = LoadPair(d, z, q);
    StorePair(d, Complex<D>(v.im, v.re), other, order[q == 0 ? 0 : m - q]);
  }
  return other;
}

// Transforms the lines in the work array x, with y as a second one. Returns
// the array with the result, which is one of the two.
template <class D, typename T>
T* RunLaneFft(D d, const LaneFft<T>& fft, T* x, T* y) {
  if (fft.convolution == nullptr) {
    for (const Stage<T>& stage : fft.stages) {
      RunAnyStage(d, stage, x, y);
      std::swap(x, y);
    }
    return x;
  }
  if (!fft.order.empty()) return RunRader(d, fft, x, y);

  const LaneFft<T>& convolution = *fft.convolution;
  const T* HWY_RESTRICT chirp = fft.chirp.data();
  const T* HWY_RESTRICT spectrum = fft.spectrum.data();
  for (size_t k = 0; k < fft.n; ++k) {
    StorePair(d, Mul(d, LoadPair(d, x, k), SetPair(d, chirp + 2 * k)), x, k);
  }
  std::fill(x + 2 * hn::Lanes(d) * fft.n, x + 2 * hn::Lanes(d) * convolution.n,
            T{0});
  T* z = RunLaneFft(d, convolution, x, y);
  // Backward: with the real and imaginary parts swapped before and after.
  for (size_t k = 0; k < convolution.n; ++k) {
    const Complex<D> v =
        Mul(d, LoadPair(d, z, k), SetPair(d, spectrum + 2 * k));
    StorePair(d, Complex<D>{v.im, v.re}, z, k);
  }
  z = RunLaneFft(d, convolution, z, z == x ? y : x);
  for (size_t k = 0; k < fft.n; ++k) {
    const Complex<D> v = LoadPair(d, z, k);
    StorePair(d, Mul(d, Complex<D>{v.im, v.re}, SetPair(d, chirp + 2 * k)), z,
              k);
  }
  return z;
}

// ---------------------------------------------------------------------------
// Between the arrays of the user, without alignment, and work arrays. `line`
// and `lane` are the steps along a line and from line to line, in complex
// numbers; `count` <= lanes is the number of lines. `swap` swaps the real and
// imaginary parts.

// Transposes the matrix of the vectors v[0..lanes).
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void Transpose(D d, hn::Vec<D>* HWY_RESTRICT v) {
  constexpr size_t kLanes = HWY_MAX_LANES_D(D);
  constexpr size_t kInBlock = 16 / sizeof(T);
  constexpr size_t kBlocks = kLanes / kInBlock;
  // Within the blocks of 16 bytes.
  for (size_t i = 0; i < kLanes; i += kInBlock) {
    if constexpr (kInBlock == 2) {
      const auto lower = hn::InterleaveLower(d, Copy(v[i]), Copy(v[i + 1]));
      const auto upper = hn::InterleaveUpper(d, Copy(v[i]), Copy(v[i + 1]));
      Assign(lower, v[i]);
      Assign(upper, v[i + 1]);
    } else {
      const hn::Repartition<double, D> dd;
      const auto a =
          hn::BitCast(dd, hn::InterleaveLower(d, Copy(v[i]), Copy(v[i + 1])));
      const auto b =
          hn::BitCast(dd, hn::InterleaveUpper(d, Copy(v[i]), Copy(v[i + 1])));
      const auto c = hn::BitCast(
          dd, hn::InterleaveLower(d, Copy(v[i + 2]), Copy(v[i + 3])));
      const auto e = hn::BitCast(
          dd, hn::InterleaveUpper(d, Copy(v[i + 2]), Copy(v[i + 3])));
      Assign(hn::BitCast(d, hn::InterleaveLower(dd, a, c)), v[i]);
      Assign(hn::BitCast(d, hn::InterleaveUpper(dd, a, c)), v[i + 1]);
      Assign(hn::BitCast(d, hn::InterleaveLower(dd, b, e)), v[i + 2]);
      Assign(hn::BitCast(d, hn::InterleaveUpper(dd, b, e)), v[i + 3]);
    }
  }
  // Then the blocks.
  static_assert(kBlocks == 1 || kBlocks == 2 || kBlocks == 4);
  if constexpr (kBlocks == 2) {
    for (size_t i = 0; i < kInBlock; ++i) {
      const auto even =
          hn::InterleaveEvenBlocks(d, Copy(v[i]), Copy(v[i + kInBlock]));
      const auto odd =
          hn::InterleaveOddBlocks(d, Copy(v[i]), Copy(v[i + kInBlock]));
      Assign(even, v[i]);
      Assign(odd, v[i + kInBlock]);
    }
  } else if constexpr (kBlocks == 4) {
    for (size_t i = 0; i < kInBlock; ++i) {
      hn::Vec<D>* HWY_RESTRICT w = v + i;
      const auto even0 =
          hn::InterleaveEvenBlocks(d, Copy(w[0]), Copy(w[kInBlock]));
      const auto odd0 =
          hn::InterleaveOddBlocks(d, Copy(w[0]), Copy(w[kInBlock]));
      const auto even1 = hn::InterleaveEvenBlocks(d, Copy(w[2 * kInBlock]),
                                                  Copy(w[3 * kInBlock]));
      const auto odd1 = hn::InterleaveOddBlocks(d, Copy(w[2 * kInBlock]),
                                                Copy(w[3 * kInBlock]));
      Assign(hn::ConcatLowerLower(d, even1, even0), w[0]);
      Assign(hn::ConcatLowerLower(d, odd1, odd0), w[kInBlock]);
      Assign(hn::ConcatUpperUpper(d, even1, even0), w[2 * kInBlock]);
      Assign(hn::ConcatUpperUpper(d, odd1, odd0), w[3 * kInBlock]);
    }
  }
}

// The part of LoadLines for lines of adjacent elements that fills vectors.
// `lane` is in units of T here.
// Returns the number of elements done, a multiple of the number of lanes.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE size_t LoadAdjacent(D d, const T* from, ptrdiff_t lane, size_t n,
                                 size_t count, bool swap, T* HWY_RESTRICT to) {
  constexpr size_t kLanes = HWY_MAX_LANES_D(D);
  hn::Vec<D> re[kLanes];
  hn::Vec<D> im[kLanes];
  const size_t re_offset = swap ? kLanes : 0;
  const size_t im_offset = kLanes - re_offset;
  size_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    // The unused lanes must not cause slow or invalid operations.
    for (size_t j = count; j < kLanes; ++j) {
      Assign(hn::Zero(d), re[j]);
      Assign(hn::Zero(d), im[j]);
    }
    for (size_t j = 0; j < count; ++j) {
      hn::Vec<D> a, b;
      hn::LoadInterleaved2(d, from + static_cast<ptrdiff_t>(j) * lane + 2 * i,
                           a, b);
      Assign(a, re[j]);
      Assign(b, im[j]);
    }
    Transpose(d, re);
    Transpose(d, im);
    for (size_t k = 0; k < kLanes; ++k) {
      T* pair = to + 2 * (i + k) * kLanes;
      hn::Store(Copy(re[k]), d, pair + re_offset);
      hn::Store(Copy(im[k]), d, pair + im_offset);
    }
  }
  return i;
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE size_t StoreAdjacent(D d, const T* HWY_RESTRICT from, T* to,
                                  ptrdiff_t lane, size_t n, size_t count,
                                  bool swap) {
  constexpr size_t kLanes = HWY_MAX_LANES_D(D);
  hn::Vec<D> re[kLanes];
  hn::Vec<D> im[kLanes];
  const size_t re_offset = swap ? kLanes : 0;
  const size_t im_offset = kLanes - re_offset;
  size_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (size_t k = 0; k < kLanes; ++k) {
      const T* pair = from + 2 * (i + k) * kLanes;
      Assign(hn::Load(d, pair + re_offset), re[k]);
      Assign(hn::Load(d, pair + im_offset), im[k]);
    }
    Transpose(d, re);
    Transpose(d, im);
    for (size_t j = 0; j < count; ++j) {
      hn::StoreInterleaved2(Copy(re[j]), Copy(im[j]), d,
                            to + static_cast<ptrdiff_t>(j) * lane + 2 * i);
    }
  }
  return i;
}

template <class D, typename T = hn::TFromD<D>>
void LoadLines(D d, const T* from, ptrdiff_t line, ptrdiff_t lane, size_t n,
               size_t count, bool swap, T* HWY_RESTRICT to) {
  const size_t lanes = hn::Lanes(d);
  const size_t re = swap ? lanes : 0;
  const size_t im = swap ? 0 : lanes;
  if (lane == 1 && count == lanes) {
    for (size_t i = 0; i < n; ++i, to += 2 * lanes) {
      hn::Vec<D> a, b;
      hn::LoadInterleaved2(d, from + 2 * static_cast<ptrdiff_t>(i) * line, a,
                           b);
      hn::Store(a, d, to + re);
      hn::Store(b, d, to + im);
    }
    return;
  }
  const size_t done =
      line == 1 ? LoadAdjacent(d, from, 2 * lane, n, count, swap, to) : 0;
  to += 2 * lanes * done;
  for (size_t i = done; i < n; ++i, to += 2 * lanes) {
    const T* row = from + 2 * static_cast<ptrdiff_t>(i) * line;
    for (size_t j = 0; j < count; ++j) {
      const T* z = row + 2 * static_cast<ptrdiff_t>(j) * lane;
      to[re + j] = z[0];
      to[im + j] = z[1];
    }
    // The unused lanes must not cause slow or invalid operations.
    for (size_t j = count; j < lanes; ++j) to[j] = to[lanes + j] = T{0};
  }
}

template <class D, typename T = hn::TFromD<D>>
void StoreLines(D d, const T* HWY_RESTRICT from, T* to, ptrdiff_t line,
                ptrdiff_t lane, size_t n, size_t count, bool swap) {
  const size_t lanes = hn::Lanes(d);
  const size_t re = swap ? lanes : 0;
  const size_t im = swap ? 0 : lanes;
  if (lane == 1 && count == lanes) {
    for (size_t i = 0; i < n; ++i, from += 2 * lanes) {
      hn::StoreInterleaved2(hn::Load(d, from + re), hn::Load(d, from + im), d,
                            to + 2 * static_cast<ptrdiff_t>(i) * line);
    }
    return;
  }
  const size_t done =
      line == 1 ? StoreAdjacent(d, from, to, 2 * lane, n, count, swap) : 0;
  from += 2 * lanes * done;
  for (size_t i = done; i < n; ++i, from += 2 * lanes) {
    T* row = to + 2 * static_cast<ptrdiff_t>(i) * line;
    for (size_t j = 0; j < count; ++j) {
      T* z = row + 2 * static_cast<ptrdiff_t>(j) * lane;
      z[0] = from[re + j];
      z[1] = from[im + j];
    }
  }
}

// ---------------------------------------------------------------------------
// SingleFft

// Multiplies the transforms of a block of columns by `twiddles` and transposes
// them into the blocks of rows, of which `rows` is the first.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void StoreRows(D d, const T* HWY_RESTRICT columns,
                            const T* HWY_RESTRICT twiddles, size_t n1,
                            size_t count, size_t row_stride,
                            T* HWY_RESTRICT rows) {
  constexpr size_t kLanes = HWY_MAX_LANES_D(D);
  hn::Vec<D> re[kLanes];
  hn::Vec<D> im[kLanes];
  for (size_t k = 0; k < n1; k += kLanes, rows += row_stride) {
    for (size_t i = 0; i < kLanes; ++i) {
      if (k + i < n1) {
        const Complex<D> v =
            Mul(d, LoadPair(d, columns, k + i), LoadPair(d, twiddles, k + i));
        Assign(v.re, re[i]);
        Assign(v.im, im[i]);
      } else {
        Assign(hn::Zero(d), re[i]);
        Assign(hn::Zero(d), im[i]);
      }
    }
    Transpose(d, re);
    Transpose(d, im);
    for (size_t j = 0; j < count; ++j) {
      StorePair(d, Complex<D>(re[j], im[j]), rows, j);
    }
  }
}

// `in` and `out` may be the same with the same step. `work` has
// fft.work_size elements.
template <class D, typename T = hn::TFromD<D>>
void RunSingleFft(D d, const SingleFft<T>& fft, const T* in, ptrdiff_t in_step,
                  T* out, ptrdiff_t out_step, bool swap, T* work) {
  const size_t lanes = hn::Lanes(d);
  if (fft.convolution != nullptr) {
    const SingleFft<T>& convolution = *fft.convolution;
    const size_t m = convolution.n;
    T* HWY_RESTRICT x = work;
    T* HWY_RESTRICT y = x + PaddedSize(m, lanes);
    T* inner_work = y + PaddedSize(m, lanes);
    const T* HWY_RESTRICT chirp = fft.chirp.data();
    const T* HWY_RESTRICT spectrum = fft.spectrum.data();
    const size_t re = swap ? 1 : 0;
    const size_t im = 1 - re;
    for (size_t k = 0; k < fft.n; ++k) {
      const T* z = in + 2 * static_cast<ptrdiff_t>(k) * in_step;
      x[2 * k] = z[re] * chirp[2 * k] - z[im] * chirp[2 * k + 1];
      x[2 * k + 1] = z[re] * chirp[2 * k + 1] + z[im] * chirp[2 * k];
    }
    std::fill(x + 2 * fft.n, x + 2 * m, T{0});
    RunSingleFft(d, convolution, x, 1, y, 1, false, inner_work);
    for (size_t k = 0; k < m; ++k) {
      const T a = y[2 * k];
      const T b = y[2 * k + 1];
      y[2 * k] = a * spectrum[2 * k] - b * spectrum[2 * k + 1];
      y[2 * k + 1] = a * spectrum[2 * k + 1] + b * spectrum[2 * k];
    }
    RunSingleFft(d, convolution, y, 1, x, 1, true, inner_work);
    for (size_t k = 0; k < fft.n; ++k) {
      T* z = out + 2 * static_cast<ptrdiff_t>(k) * out_step;
      const T a = x[2 * k];
      const T b = x[2 * k + 1];
      z[re] = a * chirp[2 * k] - b * chirp[2 * k + 1];
      z[im] = a * chirp[2 * k + 1] + b * chirp[2 * k];
    }
    return;
  }

  // With x as a matrix of n1 rows and n2 columns: transform the columns,
  // multiply element (k, j) by exp(-2 pi i j k / n), transform the rows.
  // Element (k, l) of the result is element k + n1 l of the transform.
  const size_t n1 = fft.columns->n;
  const size_t n2 = fft.rows->n;
  const size_t row_blocks = (n1 + lanes - 1) / lanes;
  const size_t row_stride = 2 * lanes * fft.row_stride;
  T* rows = work;
  T* x = work + row_blocks * row_stride;
  T* y = x + 2 * lanes * fft.columns->work_length;
  const T* HWY_RESTRICT twiddles = fft.twiddles.data();
  for (size_t j = 0; j < n2; j += lanes) {
    const size_t count = std::min(lanes, n2 - j);
    LoadLines(d, in + 2 * static_cast<ptrdiff_t>(j) * in_step,
              static_cast<ptrdiff_t>(n2) * in_step, in_step, n1, count, swap,
              x);
    const T* z = RunLaneFft(d, *fft.columns, x, y);
    StoreRows(d, z, twiddles, n1, count, row_stride, rows + 2 * lanes * j);
    twiddles += 2 * lanes * n1;
  }
  for (size_t k = 0; k < n1; k += lanes, rows += row_stride) {
    const size_t count = std::min(lanes, n1 - k);
    const T* z = RunLaneFft(d, *fft.rows, rows, x);
    StoreLines(d, z, out + 2 * static_cast<ptrdiff_t>(k) * out_step,
               static_cast<ptrdiff_t>(n1) * out_step, out_step, n2, count,
               swap);
  }
}

// ---------------------------------------------------------------------------
// Transform

// Copies a matrix of complex numbers to its transpose: element (i, j) is at
// from + 2 (i from_step + j) and goes to to + 2 (j to_step + i).
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CopyTransposed(D d, const T* from, ptrdiff_t from_step,
                                 size_t rows, size_t columns,
                                 T* HWY_RESTRICT to, ptrdiff_t to_step) {
  constexpr size_t kLanes = HWY_MAX_LANES_D(D);
  hn::Vec<D> re[kLanes];
  hn::Vec<D> im[kLanes];
  const auto source = [=](size_t i, size_t j) {
    return from + 2 * (static_cast<ptrdiff_t>(i) * from_step +
                       static_cast<ptrdiff_t>(j));
  };
  const auto target = [=](size_t i, size_t j) {
    return to + 2 * (static_cast<ptrdiff_t>(j) * to_step +
                     static_cast<ptrdiff_t>(i));
  };
  const auto copy = [&](size_t i, size_t j) {
    const T* HWY_RESTRICT z = source(i, j);
    T* HWY_RESTRICT copied = target(i, j);
    copied[0] = z[0];
    copied[1] = z[1];
  };
  // In the order in which the longer side is walked through once.
  const size_t vector_rows = rows / kLanes * kLanes;
  const size_t vector_columns = columns / kLanes * kLanes;
  const auto block = [&](size_t i, size_t j) {
    for (size_t k = 0; k < kLanes; ++k) {
      hn::Vec<D> a, b;
      hn::LoadInterleaved2(d, source(i + k, j), a, b);
      Assign(a, re[k]);
      Assign(b, im[k]);
    }
    Transpose(d, re);
    Transpose(d, im);
    for (size_t k = 0; k < kLanes; ++k) {
      hn::StoreInterleaved2(Copy(re[k]), Copy(im[k]), d, target(i, j + k));
    }
  };
  if (rows >= columns) {
    for (size_t i = 0; i < vector_rows; i += kLanes) {
      for (size_t j = 0; j < vector_columns; j += kLanes) block(i, j);
      for (size_t k = i; k < i + kLanes; ++k) {
        for (size_t j = vector_columns; j < columns; ++j) copy(k, j);
      }
    }
    for (size_t i = vector_rows; i < rows; ++i) {
      for (size_t j = 0; j < columns; ++j) copy(i, j);
    }
    return;
  }
  for (size_t j = 0; j < vector_columns; j += kLanes) {
    for (size_t i = 0; i < vector_rows; i += kLanes) block(i, j);
    for (size_t k = j; k < j + kLanes; ++k) {
      for (size_t i = vector_rows; i < rows; ++i) copy(i, k);
    }
  }
  for (size_t j = vector_columns; j < columns; ++j) {
    for (size_t i = 0; i < rows; ++i) copy(i, j);
  }
}

// All lines along the loop pass.lanes, with a buffer; see Pass::buffer_lines.
template <class D, typename T = hn::TFromD<D>>
void RunBufferedLines(D d, const Pass<T>& pass, bool swap, const T* in, T* out,
                      T* work) {
  const Loop& line = pass.line;
  const Loop& lane = pass.lanes;
  const ptrdiff_t step = static_cast<ptrdiff_t>(pass.buffer_step);
  T* buffer = work + pass.single_fft->work_size;
  for (size_t j = 0; j < lane.n; j += pass.buffer_lines) {
    const size_t count = std::min(pass.buffer_lines, lane.n - j);
    const T* from = in + 2 * static_cast<ptrdiff_t>(j) * lane.in;
    T* to = out + 2 * static_cast<ptrdiff_t>(j) * lane.out;
    const bool copy_in = line.in != 1;
    const bool copy_out = line.out != 1;
    if (copy_in) CopyTransposed(d, from, line.in, line.n, count, buffer, step);
    for (size_t i = 0; i < count; ++i) {
      const ptrdiff_t offset = 2 * static_cast<ptrdiff_t>(i);
      RunSingleFft(d, *pass.single_fft,
                   copy_in ? buffer + offset * step : from + offset * lane.in,
                   1,
                   copy_out ? buffer + offset * step : to + offset * lane.out,
                   1, swap, work);
    }
    if (copy_out) CopyTransposed(d, buffer, step, count, line.n, to, line.out);
  }
}

// All lines along the loop pass.lanes.
template <class D, typename T = hn::TFromD<D>>
void RunLines(D d, const Pass<T>& pass, bool swap, const T* in, T* out,
              T* work) {
  if (pass.buffer_lines != 0) {
    return RunBufferedLines(d, pass, swap, in, out, work);
  }
  const size_t lanes = hn::Lanes(d);
  const Loop& line = pass.line;
  const Loop& lane = pass.lanes;
  for (size_t j = 0; j < lane.n; j += lanes) {
    const size_t count = std::min(lanes, lane.n - j);
    const T* from = in + 2 * static_cast<ptrdiff_t>(j) * lane.in;
    T* to = out + 2 * static_cast<ptrdiff_t>(j) * lane.out;
    if (count <= pass.max_single) {
      for (size_t i = 0; i < count; ++i) {
        const ptrdiff_t offset = 2 * static_cast<ptrdiff_t>(i);
        RunSingleFft(d, *pass.single_fft, from + offset * lane.in, line.in,
                     to + offset * lane.out, line.out, swap, work);
      }
      continue;
    }
    T* y = work + 2 * lanes * pass.lane_fft->work_length;
    LoadLines(d, from, line.in, lane.in, line.n, count, swap, work);
    const T* z = RunLaneFft(d, *pass.lane_fft, work, y);
    StoreLines(d, z, to, line.out, lane.out, line.n, count, swap);
  }
}

// The outer loops of a pass, from number `level` on.
template <class D, typename T = hn::TFromD<D>>
void RunLoops(D d, const Pass<T>& pass, size_t level, bool swap, const T* in,
              T* out, T* work) {
  if (level == pass.outer.size()) {
    return RunLines(d, pass, swap, in, out, work);
  }
  const Loop& loop = pass.outer[level];
  for (size_t i = 0; i < loop.n; ++i) {
    const ptrdiff_t offset = 2 * static_cast<ptrdiff_t>(i);
    RunLoops(d, pass, level + 1, swap, in + offset * loop.in,
             out + offset * loop.out, work);
  }
}

template <typename T>
void Execute(const Transform<T>& transform, const T* in, T* out, T* work) {
  const hn::ScalableTag<T> d;
  for (const Pass<T>& pass : transform.passes) {
    RunLoops(d, pass, 0, transform.backward, in, out, work);
    in = out;
  }
}

// ---------------------------------------------------------------------------
// RealPass. All steps are in units of T.

// Loads element j of the real lines into vector j of the work array.
template <class D, typename T = hn::TFromD<D>>
void LoadReals(D d, const T* from, ptrdiff_t line, ptrdiff_t lane, size_t n,
               size_t count, T* HWY_RESTRICT to) {
  const size_t lanes = hn::Lanes(d);
  if (lane == 1 && count == lanes) {
    for (size_t i = 0; i < n; ++i) {
      hn::Store(hn::LoadU(d, from + static_cast<ptrdiff_t>(i) * line), d,
                to + i * lanes);
    }
    return;
  }
  size_t i =
      line == 1 ? 2 * LoadAdjacent(d, from, lane, n / 2, count, false, to) : 0;
  for (; i < n; ++i) {
    const T* row = from + static_cast<ptrdiff_t>(i) * line;
    for (size_t j = 0; j < count; ++j) {
      to[i * lanes + j] = row[static_cast<ptrdiff_t>(j) * lane];
    }
    for (size_t j = count; j < lanes; ++j) to[i * lanes + j] = T{0};
  }
}

// The reverse; with `swap`, vectors 2 i and 2 i + 1 are exchanged. n is even
// then.
template <class D, typename T = hn::TFromD<D>>
void StoreReals(D d, const T* HWY_RESTRICT from, T* to, ptrdiff_t line,
                ptrdiff_t lane, size_t n, size_t count, bool swap) {
  const size_t lanes = hn::Lanes(d);
  const size_t flip = swap ? 1 : 0;
  if (lane == 1 && count == lanes) {
    for (size_t i = 0; i < n; ++i) {
      hn::StoreU(hn::Load(d, from + (i ^ flip) * lanes), d,
                 to + static_cast<ptrdiff_t>(i) * line);
    }
    return;
  }
  size_t i =
      line == 1 ? 2 * StoreAdjacent(d, from, to, lane, n / 2, count, swap) : 0;
  for (; i < n; ++i) {
    T* row = to + static_cast<ptrdiff_t>(i) * line;
    for (size_t j = 0; j < count; ++j) {
      row[static_cast<ptrdiff_t>(j) * lane] = from[(i ^ flip) * lanes + j];
    }
  }
}

// X[k] and conj(X[h-k]) for a = Z[k], b = Z[h-k], w = w^k; see RealPass.
template <class D>
HWY_INLINE void SplitPair(D d, const Complex<D>& a, const Complex<D>& b,
                          const Complex<D>& w, Complex<D>& first,
                          Complex<D>& last) {
  const auto half = hn::Set(d, hn::TFromD<D>(0.5));
  const Complex<D> even(hn::Mul(half, hn::Add(a.re, b.re)),
                        hn::Mul(half, hn::Sub(a.im, b.im)));
  const Complex<D> dif(hn::Mul(half, hn::Sub(a.re, b.re)),
                       hn::Mul(half, hn::Add(a.im, b.im)));
  const Complex<D> odd = Mul(d, dif, w);
  first = SubI(d, even, odd);
  last = AddI(d, even, odd);
}

// The reverse, without the factor 1/2: Z[k] and conj(Z[h-k]) for a = X[k],
// b = X[h-k].
template <class D>
HWY_INLINE void JoinPair(D d, const Complex<D>& a, const Complex<D>& b,
                         const Complex<D>& w, Complex<D>& first,
                         Complex<D>& last) {
  const Complex<D> sum(hn::Add(a.re, b.re), hn::Sub(a.im, b.im));
  const Complex<D> dif(hn::Sub(a.re, b.re), hn::Add(a.im, b.im));
  const Complex<D> odd = Mul(d, dif, Complex<D>(w.re, hn::Neg(w.im)));
  first = AddI(d, sum, odd);
  last = SubI(d, sum, odd);
}

// Does k = 1..h/2 of these for one line of interleaved numbers: `from` and
// `to` are elements 0, the steps are in units of T.
template <bool kSplit, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void SplitOrJoinLine(D d, size_t h, const T* HWY_RESTRICT twiddles,
                                  const T* HWY_RESTRICT from,
                                  ptrdiff_t from_step, T* HWY_RESTRICT to,
                                  ptrdiff_t to_step) {
  // Vectors of numbers k and, in reverse order, h - k, up to the middle.
  size_t k = 1;
  const size_t lanes = hn::Lanes(d);
  if (from_step == 2 && to_step == 2) {
    for (; 2 * (k + lanes) <= h + 1; k += lanes) {
      const size_t mirror = h - k - lanes + 1;
      Complex<D> a, b, w, first, last;
      hn::LoadInterleaved2(d, from + 2 * k, a.re, a.im);
      hn::LoadInterleaved2(d, from + 2 * mirror, b.re, b.im);
      hn::LoadInterleaved2(d, twiddles + 2 * k, w.re, w.im);
      const Complex<D> reversed(hn::Reverse(d, b.re), hn::Reverse(d, b.im));
      if constexpr (kSplit) {
        SplitPair(d, a, reversed, w, first, last);
      } else {
        JoinPair(d, a, reversed, w, first, last);
      }
      hn::StoreInterleaved2(first.re, first.im, d, to + 2 * k);
      hn::StoreInterleaved2(hn::Reverse(d, last.re),
                            hn::Reverse(d, hn::Neg(last.im)), d,
                            to + 2 * mirror);
    }
  }
  using D1 = hn::CappedTag<T, 1>;
  const D1 d1;
  for (; k <= h / 2; ++k) {
    const T* a = from + static_cast<ptrdiff_t>(k) * from_step;
    const T* b = from + static_cast<ptrdiff_t>(h - k) * from_step;
    Complex<D1> first, last;
    if constexpr (kSplit) {
      SplitPair(d1, SetPair(d1, a), SetPair(d1, b),
                SetPair(d1, twiddles + 2 * k), first, last);
    } else {
      JoinPair(d1, SetPair(d1, a), SetPair(d1, b),
               SetPair(d1, twiddles + 2 * k), first, last);
    }
    T* to_first = to + static_cast<ptrdiff_t>(k) * to_step;
    T* to_last = to + static_cast<ptrdiff_t>(h - k) * to_step;
    to_first[0] = hn::GetLane(first.re);
    to_first[1] = hn::GetLane(first.im);
    to_last[0] = hn::GetLane(last.re);
    to_last[1] = -hn::GetLane(last.im);
  }
}

// The spectrum X of real lines of length 2 h from the transform Z of the
// complex ones, h >= 1; see RealPass.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void SplitSpectrum(D d, size_t h, const T* HWY_RESTRICT twiddles,
                                const T* HWY_RESTRICT z, T* HWY_RESTRICT x) {
  const Complex<D> z0 = LoadPair(d, z, 0);
  StorePair(d, Complex<D>(hn::Add(z0.re, z0.im), hn::Zero(d)), x, 0);
  StorePair(d, Complex<D>(hn::Sub(z0.re, z0.im), hn::Zero(d)), x, h);
  for (size_t k = 1; k <= h / 2; ++k) {
    Complex<D> first, last;
    SplitPair(d, LoadPair(d, z, k), LoadPair(d, z, h - k),
              SetPair(d, twiddles + 2 * k), first, last);
    StorePair(d, first, x, k);
    StorePair(d, Complex<D>(last.re, hn::Neg(last.im)), x, h - k);
  }
}

// The reverse, without the factor 1/2 and with the real and imaginary parts
// of Z swapped, for a backward transform.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void JoinSpectrum(D d, size_t h, const T* HWY_RESTRICT twiddles,
                               const T* HWY_RESTRICT x, T* HWY_RESTRICT z) {
  const auto x0 = LoadPair(d, x, 0).re;
  const auto xh = LoadPair(d, x, h).re;
  StorePair(d, Complex<D>(hn::Sub(x0, xh), hn::Add(x0, xh)), z, 0);
  for (size_t k = 1; k <= h / 2; ++k) {
    Complex<D> first, last;
    JoinPair(d, LoadPair(d, x, k), LoadPair(d, x, h - k),
             SetPair(d, twiddles + 2 * k), first, last);
    StorePair(d, Complex<D>(first.im, first.re), z, k);
    StorePair(d, Complex<D>(hn::Neg(last.im), last.re), z, h - k);
  }
}

// A block of `count` <= lanes real lines to their spectra.
template <class D, typename T = hn::TFromD<D>>
void RunRealToComplex(D d, const RealPass<T>& pass, const T* in, T* out,
                      size_t count, T* x) {
  const size_t lanes = hn::Lanes(d);
  const size_t n = pass.line.n;
  T* y = x + 2 * lanes * (pass.lane_fft->work_length + 1);
  LoadReals(d, in, pass.line.in, pass.lanes.in, n, count, x);
  if (n % 2 != 0) {
    // From the last one on, so that none is overwritten before it is read.
    for (size_t i = n; i-- > 0;) {
      StorePair(d, Complex<D>(hn::Load(d, x + i * lanes), hn::Zero(d)), x, i);
    }
  }
  T* z = RunLaneFft(d, *pass.lane_fft, x, y);
  if (n % 2 != 0) {
    hn::Store(hn::Zero(d), d, z + lanes);  // the sum of real numbers
  } else {
    T* spectrum = z == x ? y : x;
    SplitSpectrum(d, n / 2, pass.twiddles.data(), z, spectrum);
    z = spectrum;
  }
  StoreLines(d, z, out, pass.line.out / 2, pass.lanes.out / 2, n / 2 + 1, count,
             false);
}

template <class D, typename T = hn::TFromD<D>>
void RunComplexToReal(D d, const RealPass<T>& pass, const T* in, T* out,
                      size_t count, T* x) {
  const size_t lanes = hn::Lanes(d);
  const size_t n = pass.line.n;
  T* y = x + 2 * lanes * (pass.lane_fft->work_length + 1);
  if (n % 2 == 0) {
    LoadLines(d, in, pass.line.in / 2, pass.lanes.in / 2, n / 2 + 1, count,
              false, y);
    JoinSpectrum(d, n / 2, pass.twiddles.data(), y, x);
    const T* z = RunLaneFft(d, *pass.lane_fft, x, y);
    StoreReals(d, z, out, pass.line.out, pass.lanes.out, n, count, true);
    return;
  }
  // The whole spectrum, with the real and imaginary parts swapped.
  LoadLines(d, in, pass.line.in / 2, pass.lanes.in / 2, n / 2 + 1, count, true,
            x);
  hn::Store(hn::Zero(d), d, x);
  for (size_t k = 1; k <= n / 2; ++k) {
    const Complex<D> v = LoadPair(d, x, k);
    StorePair(d, Complex<D>(hn::Neg(v.re), v.im), x, n - k);
  }
  T* z = RunLaneFft(d, *pass.lane_fft, x, y);
  for (size_t i = 0; i < n; ++i) {
    hn::Store(hn::Load(d, z + (2 * i + 1) * lanes), d, z + i * lanes);
  }
  StoreReals(d, z, out, pass.line.out, pass.lanes.out, n, count, false);
}

// The same for one line, with a SingleFft.
template <class D, typename T = hn::TFromD<D>>
void RunSingleRealToComplex(D d, const RealPass<T>& pass, const T* in, T* out,
                            T* z) {
  const size_t n = pass.line.n;
  const ptrdiff_t in_step = pass.line.in;
  const ptrdiff_t out_step = pass.line.out;
  T* work = z + PaddedSize(pass.single_fft->n, hn::Lanes(d));
  const auto element = [=](size_t k) {
    return out + static_cast<ptrdiff_t>(k) * out_step;
  };
  if (n % 2 != 0) {
    for (size_t i = 0; i < n; ++i) {
      z[2 * i] = in[static_cast<ptrdiff_t>(i) * in_step];
      z[2 * i + 1] = T{0};
    }
    RunSingleFft(d, *pass.single_fft, z, 1, z, 1, false, work);
    z[1] = T{0};
    for (size_t k = 0; k <= n / 2; ++k) {
      T* to = element(k);
      to[0] = z[2 * k];
      to[1] = z[2 * k + 1];
    }
    return;
  }
  if (in_step == 1) {
    RunSingleFft(d, *pass.single_fft, in, 1, z, 1, false, work);
  } else {
    for (size_t i = 0; i < n; ++i) {
      z[i] = in[static_cast<ptrdiff_t>(i) * in_step];
    }
    RunSingleFft(d, *pass.single_fft, z, 1, z, 1, false, work);
  }
  // As in SplitSpectrum.
  const size_t h = n / 2;
  const T* HWY_RESTRICT twiddles = pass.twiddles.data();
  T* first = element(0);
  T* last = element(h);
  first[0] = z[0] + z[1];
  first[1] = T{0};
  last[0] = z[0] - z[1];
  last[1] = T{0};
  SplitOrJoinLine<true>(d, h, twiddles, z, 2, out, out_step);
}

template <class D, typename T = hn::TFromD<D>>
void RunSingleComplexToReal(D d, const RealPass<T>& pass, const T* in, T* out,
                            T* z) {
  const size_t n = pass.line.n;
  const ptrdiff_t in_step = pass.line.in;
  const ptrdiff_t out_step = pass.line.out;
  T* work = z + PaddedSize(pass.single_fft->n, hn::Lanes(d));
  const auto element = [=](size_t k) {
    return in + static_cast<ptrdiff_t>(k) * in_step;
  };
  if (n % 2 != 0) {
    z[0] = element(0)[0];
    z[1] = T{0};
    for (size_t k = 1; k <= n / 2; ++k) {
      const T* from = element(k);
      z[2 * k] = from[0];
      z[2 * k + 1] = from[1];
      z[2 * (n - k)] = from[0];
      z[2 * (n - k) + 1] = -from[1];
    }
    RunSingleFft(d, *pass.single_fft, z, 1, z, 1, true, work);
    for (size_t i = 0; i < n; ++i) {
      out[static_cast<ptrdiff_t>(i) * out_step] = z[2 * i];
    }
    return;
  }
  // As in JoinSpectrum, but without swapping.
  const size_t h = n / 2;
  const T* HWY_RESTRICT twiddles = pass.twiddles.data();
  z[0] = element(0)[0] + element(h)[0];
  z[1] = element(0)[0] - element(h)[0];
  SplitOrJoinLine<false>(d, h, twiddles, in, in_step, z, 2);
  if (out_step == 1) {
    RunSingleFft(d, *pass.single_fft, z, 1, out, 1, true, work);
    return;
  }
  RunSingleFft(d, *pass.single_fft, z, 1, z, 1, true, work);
  for (size_t i = 0; i < n; ++i) {
    out[static_cast<ptrdiff_t>(i) * out_step] = z[i];
  }
}

// The outer loops of the pass, from number `level` on.
template <class D, typename T = hn::TFromD<D>>
void RunRealLoops(D d, const RealPass<T>& pass, size_t level, const T* in,
                  T* out, T* work) {
  if (level < pass.outer.size()) {
    const Loop& loop = pass.outer[level];
    for (size_t i = 0; i < loop.n; ++i) {
      RunRealLoops(d, pass, level + 1, in + static_cast<ptrdiff_t>(i) * loop.in,
                   out + static_cast<ptrdiff_t>(i) * loop.out, work);
    }
    return;
  }
  const size_t lanes = hn::Lanes(d);
  for (size_t j = 0; j < pass.lanes.n; j += lanes) {
    const size_t count = std::min(lanes, pass.lanes.n - j);
    const T* from = in + static_cast<ptrdiff_t>(j) * pass.lanes.in;
    T* to = out + static_cast<ptrdiff_t>(j) * pass.lanes.out;
    if (count > pass.max_single) {
      if (pass.to_real) {
        RunComplexToReal(d, pass, from, to, count, work);
      } else {
        RunRealToComplex(d, pass, from, to, count, work);
      }
      continue;
    }
    for (size_t i = 0; i < count; ++i) {
      if (pass.to_real) {
        RunSingleComplexToReal(d, pass, from, to, work);
      } else {
        RunSingleRealToComplex(d, pass, from, to, work);
      }
      from += pass.lanes.in;
      to += pass.lanes.out;
    }
  }
}

template <typename T>
void ExecuteReal(const RealPass<T>& pass, const T* in, T* out, T* work) {
  RunRealLoops(hn::ScalableTag<T>(), pass, 0, in, out, work);
}

template <typename T>
const Kernels<T>* GetKernels() {
  static const Kernels<T> kernels = {hn::Lanes(hn::ScalableTag<T>()),
                                     &Execute<T>, &ExecuteReal<T>};
  return &kernels;
}

}  // namespace HWY_NAMESPACE
}  // namespace hwyfft
HWY_AFTER_NAMESPACE();

#endif  // include guard
