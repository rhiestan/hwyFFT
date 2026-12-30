// A libFuzzer target for the C interface: makes a plan from arbitrary
// arguments, executes it if the arrays are small, and checks
//   - that valid arguments with the default layout give a plan,
//   - the results, against a transform by the definition,
//   - that nothing but the outputs is written, and the gaps between the inputs
//     (NaNs) are not used; AddressSanitizer finds what is outside of the
//     arrays.
//
// Compile hwyFFT with
//   -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all
// and link this file to it with -fsanitize=fuzzer,address,undefined. The
// environment variable HWYFFT_TARGET chooses the SIMD target.
//
// With clang-cl, also define _DISABLE_VECTOR_ANNOTATION and
// _DISABLE_STRING_ANNOTATION for both, and use the static runtime (/MT), like
// the libFuzzer that comes with LLVM.
#include <fuzzer/FuzzedDataProvider.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <complex>
#include <map>
#include <random>
#include <vector>

#include "hwyfft/hwyfft.h"

namespace {

using Complex = std::complex<double>;

enum Kind { kC2c, kR2c, kC2r };

struct Layout {
  bool has_nembed = false;
  std::vector<int> nembed;
  int stride = 1;
  int dist = 0;
};

struct Problem {
  Kind kind = kC2c;
  bool is_float = false;
  bool in_place = false;
  bool other_arrays = false;  // execute_dft instead of execute
  bool default_layout = false;
  std::vector<int> n;
  int howmany = 1;
  int sign = HWYFFT_FORWARD;
  unsigned flags = 0;
  Layout in, out;
  size_t offset = 0;
  uint32_t seed = 0;
};

template <typename T>
struct Api;
#define DEFINE_API(X, R)                                     \
  template <>                                                \
  struct Api<R> {                                            \
    using C = X##_complex;                                   \
    using Plan = X##_plan;                                   \
    static constexpr auto C2c = &X##_plan_many_dft;          \
    static constexpr auto R2c = &X##_plan_many_dft_r2c;      \
    static constexpr auto C2r = &X##_plan_many_dft_c2r;      \
    static constexpr auto Execute = &X##_execute;            \
    static constexpr auto ExecuteC2c = &X##_execute_dft;     \
    static constexpr auto ExecuteR2c = &X##_execute_dft_r2c; \
    static constexpr auto ExecuteC2r = &X##_execute_dft_c2r; \
    static constexpr auto Destroy = &X##_destroy_plan;       \
  }
DEFINE_API(hwyfft, double);
DEFINE_API(hwyfftf, float);

// What the inputs led to, printed at the end.
struct Counts {
  ~Counts() {
    fprintf(stderr,
            "plans refused %lld, only made %lld, executed %lld, "
            "of these compared %lld\n",
            refused, planned, executed, compared);
  }
  long long refused = 0, planned = 0, executed = 0, compared = 0;
} counts;

void Print(const Problem& p) {
  const auto list = [](const std::vector<int>& v) {
    for (const int x : v) fprintf(stderr, " %d", x);
  };
  fprintf(stderr, "%s %s, n =", p.is_float ? "float" : "double",
          p.kind == kC2c   ? "c2c"
          : p.kind == kR2c ? "r2c"
                           : "c2r");
  list(p.n);
  fprintf(stderr, ", howmany %d, sign %d, flags %x, %s, offset %d%s\n",
          p.howmany, p.sign, p.flags, p.in_place ? "in place" : "out of place",
          static_cast<int>(p.offset), p.other_arrays ? ", execute_dft" : "");
  for (const Layout* l : {&p.in, &p.out}) {
    fprintf(stderr, "  %s: stride %d, dist %d, nembed",
            l == &p.in ? "in" : "out", l->stride, l->dist);
    if (l->has_nembed) {
      list(l->nembed);
    } else {
      fprintf(stderr, " NULL");
    }
    fprintf(stderr, "\n");
  }
}

void Fail(const Problem& p, const char* what) {
  fprintf(stderr, "FAILED: %s\n", what);
  Print(p);
  abort();
}

// The positions, in units of T from the array's pointer, of all numbers of an
// array: element i of transform k is at [k * size + i]; complex numbers have
// their imaginary part one further.
std::vector<int64_t> Positions(const std::vector<int>& n, int howmany,
                               const Layout& layout,
                               const std::vector<int>& nembed, int width) {
  int64_t size = 1;
  for (const int length : n) size *= length;
  std::vector<int64_t> positions;
  positions.reserve(static_cast<size_t>(size * howmany));
  for (int64_t k = 0; k < howmany; ++k) {
    for (int64_t i = 0; i < size; ++i) {
      int64_t rest = i;
      // Unsigned, as the step along dimensions of length 1 may overflow.
      uint64_t step = static_cast<uint64_t>(int64_t{layout.stride});
      int64_t position = howmany > 1 ? k * layout.dist : 0;
      for (size_t d = n.size(); d-- > 0;) {
        position +=
            static_cast<int64_t>(static_cast<uint64_t>(rest % n[d]) * step);
        rest /= n[d];
        if (d > 0) step *= static_cast<uint64_t>(int64_t{nembed[d]});
      }
      positions.push_back(position * width);
    }
  }
  return positions;
}

const std::vector<Complex>& Roots(size_t n) {
  static std::map<size_t, std::vector<Complex>> roots;
  std::vector<Complex>& w = roots[n];
  for (size_t k = w.size(); k < n; ++k) {
    w.push_back(
        std::polar(1.0, 2.0 * 3.14159265358979323846 * static_cast<double>(k) /
                            static_cast<double>(n)));
  }
  return w;
}

// Transforms along one dimension by the definition.
__attribute__((no_sanitize("address", "undefined", "coverage"))) void Dft(
    std::vector<Complex>& x, size_t start, size_t n, size_t step, int sign) {
  const Complex* w = Roots(n).data();
  std::vector<Complex> y(n);
  for (size_t j = 0; j < n; ++j) {
    double re = 0.0;
    double im = 0.0;
    size_t r = 0;
    const Complex* from = x.data() + start;
    for (size_t k = 0; k < n; ++k) {
      const double a = from[k * step].real();
      const double b = from[k * step].imag();
      const double c = w[r].real();
      const double s = sign * w[r].imag();
      re += a * c - b * s;
      im += a * s + b * c;
      r += j;
      if (r >= n) r -= n;
    }
    y[j] = {re, im};
  }
  for (size_t j = 0; j < n; ++j) x[start + j * step] = y[j];
}

void DftDimension(std::vector<Complex>& x, const std::vector<int>& n, size_t d,
                  int sign) {
  size_t step = 1;
  for (size_t i = d + 1; i < n.size(); ++i) step *= static_cast<size_t>(n[i]);
  const size_t length = static_cast<size_t>(n[d]);
  for (size_t i = 0; i < x.size(); ++i) {
    if (i / step % length == 0) Dft(x, i, length, step, sign);
  }
}

// The transform of the input x: real numbers have imaginary part 0.
std::vector<Complex> Expected(const Problem& p, std::vector<Complex> x) {
  const size_t last = p.n.size() - 1;
  const size_t line = static_cast<size_t>(p.n[last]);
  const size_t half = line / 2 + 1;
  if (p.kind == kC2r) {
    std::vector<int> half_n = p.n;
    half_n[last] = static_cast<int>(half);
    for (size_t d = 0; d < last; ++d) DftDimension(x, half_n, d, 1);
    std::vector<Complex> whole;
    for (size_t i = 0; i < x.size(); i += half) {
      for (size_t k = 0; k < line; ++k) {
        Complex z = k < half ? x[i + k] : std::conj(x[i + line - k]);
        if (k == 0 || 2 * k == line) z = z.real();
        whole.push_back(z);
      }
    }
    DftDimension(whole, p.n, last, 1);
    return whole;
  }
  for (size_t d = 0; d <= last; ++d) {
    DftDimension(x, p.n, d, p.kind == kC2c ? p.sign : -1);
  }
  if (p.kind == kC2c) return x;
  std::vector<Complex> y;
  for (size_t i = 0; i < x.size(); ++i) {
    if (i % line < half) y.push_back(x[i]);
  }
  return y;
}

// An array that covers exactly the positions, after `offset` more numbers.
template <typename T>
struct Array {
  Array(int64_t low, int64_t high, size_t offset)
      : size(offset + static_cast<size_t>(high - low)),
        base(static_cast<T*>(malloc(std::max<size_t>(size, 1) * sizeof(T)))),
        origin(static_cast<int64_t>(offset) - low) {
    if (base == nullptr) abort();
    std::fill(base, base + size, static_cast<T>(NAN));
  }
  ~Array() { free(base); }
  Array(const Array&) = delete;
  Array& operator=(const Array&) = delete;
  T* Pointer() const { return base + origin; }
  std::vector<T> Contents() const { return {base, base + size}; }

  size_t size;
  T* base;
  int64_t origin;
};

template <typename T>
bool SameBits(const std::vector<T>& a, const T* b) {
  return a.empty() || memcmp(a.data(), b, a.size() * sizeof(T)) == 0;
}

template <typename T>
typename Api<T>::Plan MakePlan(const Problem& p, T* in, T* out) {
  using C = typename Api<T>::C;
  const int rank = static_cast<int>(p.n.size());
  const int* n = p.n.data();
  const int* inembed = p.in.has_nembed ? p.in.nembed.data() : nullptr;
  const int* onembed = p.out.has_nembed ? p.out.nembed.data() : nullptr;
  C* complex_in = reinterpret_cast<C*>(in);
  C* complex_out = reinterpret_cast<C*>(out);
  switch (p.kind) {
    case kC2c:
      return Api<T>::C2c(rank, n, p.howmany, complex_in, inembed, p.in.stride,
                         p.in.dist, complex_out, onembed, p.out.stride,
                         p.out.dist, p.sign, p.flags);
    case kR2c:
      return Api<T>::R2c(rank, n, p.howmany, in, inembed, p.in.stride,
                         p.in.dist, complex_out, onembed, p.out.stride,
                         p.out.dist, p.flags);
    default:
      return Api<T>::C2r(rank, n, p.howmany, complex_in, inembed, p.in.stride,
                         p.in.dist, out, onembed, p.out.stride, p.out.dist,
                         p.flags);
  }
}

template <typename T>
void Execute(const Problem& p, typename Api<T>::Plan plan, T* in, T* out) {
  using C = typename Api<T>::C;
  if (!p.other_arrays) {
    Api<T>::Execute(plan);
  } else if (p.kind == kC2c) {
    Api<T>::ExecuteC2c(plan, reinterpret_cast<C*>(in),
                       reinterpret_cast<C*>(out));
  } else if (p.kind == kR2c) {
    Api<T>::ExecuteR2c(plan, in, reinterpret_cast<C*>(out));
  } else {
    Api<T>::ExecuteC2r(plan, reinterpret_cast<C*>(in), out);
  }
}

// Whether the array of a valid layout is small enough to execute the plan.
bool IsSmall(const std::vector<int>& n, int howmany, const Layout& layout,
             const std::vector<int>& nembed) {
  double extent = 0.0;
  double step = fabs(static_cast<double>(layout.stride));
  for (size_t d = n.size(); d-- > 0;) {
    extent += step * (n[d] - 1);
    if (d > 0) step *= fabs(static_cast<double>(nembed[d]));
  }
  extent += fabs(static_cast<double>(layout.dist)) * (howmany - 1);
  return extent < 1 << 16;
}

template <typename T>
void Check(const Problem& p) {
  bool valid = p.howmany >= 0 && (p.flags & HWYFFT_WISDOM_ONLY) == 0 &&
               (p.kind != kC2c || p.sign == 1 || p.sign == -1);
  double elements = std::max(p.howmany, 1);
  for (const int length : p.n) {
    valid = valid && length >= 1;
    elements *= std::max(length, 1);
  }
  // Would need much memory (unless it is invalid or not addressable).
  if (valid && elements > 1 << 16 && elements < 0x1p59) return;

  std::vector<int> in_n = p.n;
  std::vector<int> out_n = p.n;
  std::vector<int> in_embed = p.in.has_nembed ? p.in.nembed : p.n;
  std::vector<int> out_embed = p.out.has_nembed ? p.out.nembed : p.n;
  if (valid && p.kind != kC2c) {
    const int half = p.n.back() / 2 + 1;
    const bool r2c = p.kind == kR2c;
    (r2c ? out_n : in_n).back() = half;
    if (!(r2c ? p.out : p.in).has_nembed) {
      (r2c ? out_embed : in_embed).back() = half;
    }
    if (p.in_place && !(r2c ? p.in : p.out).has_nembed) {
      (r2c ? in_embed : out_embed).back() =
          static_cast<int>(std::min<int64_t>(int64_t{2} * half, INT_MAX));
    }
  }
  const int in_width = p.kind == kR2c ? 1 : 2;
  const int out_width = p.kind == kC2r ? 1 : 2;

  const bool execute = valid && elements <= 1 << 13 &&
                       IsSmall(in_n, p.howmany, p.in, in_embed) &&
                       IsSmall(out_n, p.howmany, p.out, out_embed);
  T dummy[4] = {};
  if (!execute) {
    const auto plan = MakePlan<T>(p, dummy, p.in_place ? dummy : dummy + 2);
    if (plan != nullptr && !valid) Fail(p, "a plan for invalid arguments");
    if (plan == nullptr && valid && p.default_layout && elements <= 1 << 16) {
      Fail(p, "no plan");
    }
    Api<T>::Destroy(plan);
    ++(plan == nullptr ? counts.refused : counts.planned);
    return;
  }

  const std::vector<int64_t> from =
      Positions(in_n, p.howmany, p.in, in_embed, in_width);
  const std::vector<int64_t> to =
      Positions(out_n, p.howmany, p.out, out_embed, out_width);
  const auto low = [](const std::vector<int64_t>& v) {
    return v.empty() ? 0 : *std::min_element(v.begin(), v.end());
  };
  const auto high = [](const std::vector<int64_t>& v, int width) {
    return v.empty() ? 0 : *std::max_element(v.begin(), v.end()) + width;
  };
  int64_t in_low = low(from);
  int64_t in_high = high(from, in_width);
  int64_t out_low = low(to);
  int64_t out_high = high(to, out_width);
  if (p.in_place) {
    in_low = out_low = std::min(in_low, out_low);
    in_high = out_high = std::max(in_high, out_high);
  }
  Array<T> x(in_low, in_high, p.offset);
  Array<T> separate(p.in_place ? 0 : out_low, p.in_place ? 0 : out_high,
                    p.offset / 2);
  Array<T>& y = p.in_place ? x : separate;

  const auto plan = p.other_arrays
                        ? MakePlan<T>(p, dummy, p.in_place ? dummy : dummy + 2)
                        : MakePlan<T>(p, x.Pointer(), y.Pointer());
  if (plan == nullptr) {
    if (p.default_layout) Fail(p, "no plan");
    ++counts.refused;
    return;
  }

  std::minstd_rand random(p.seed);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const int64_t position : from) {
    for (int i = 0; i < in_width; ++i) {
      x.base[x.origin + position + i] = static_cast<T>(uniform(random));
    }
  }
  // Inputs may be in the same place: read what is really there.
  std::vector<Complex> input;
  for (const int64_t position : from) {
    const T* z = x.base + x.origin + position;
    input.emplace_back(z[0], in_width == 2 ? z[1] : T(0));
  }

  const std::vector<T> x_before = x.Contents();
  std::vector<T> y_expected = y.Contents();
  Execute<T>(p, plan, x.Pointer(), y.Pointer());
  Api<T>::Destroy(plan);
  ++counts.executed;

  if (!p.in_place && !SameBits(x_before, x.base)) Fail(p, "input modified");
  std::vector<int64_t> sorted;
  for (const int64_t position : to) {
    for (int i = 0; i < out_width; ++i) {
      const int64_t j = y.origin + position + i;
      y_expected[static_cast<size_t>(j)] = y.base[j];
      sorted.push_back(j);
    }
  }
  if (!SameBits(y_expected, y.base)) Fail(p, "written outside of the output");
  std::sort(sorted.begin(), sorted.end());
  // Outputs in the same place: the result is not defined.
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return;

  double lengths = 0.0;
  for (const int length : p.n) lengths += length;
  if (p.howmany == 0 || elements * lengths > 1 << 21) return;
  ++counts.compared;
  const size_t in_size = from.size() / static_cast<size_t>(p.howmany);
  const size_t out_size = to.size() / static_cast<size_t>(p.howmany);
  const double n = elements / p.howmany;
  const double eps = p.is_float ? 0x1p-23 : 0x1p-52;
  const double limit = 4.0 * eps * std::max(1.0, log2(n)) + 1e-12;
  for (size_t k = 0; k < static_cast<size_t>(p.howmany); ++k) {
    const auto begin = input.begin() + static_cast<ptrdiff_t>(k * in_size);
    const std::vector<Complex> line(begin,
                                    begin + static_cast<ptrdiff_t>(in_size));
    double norm = 0.0;
    for (const Complex z : line) norm += std::norm(z);
    const std::vector<Complex> expected = Expected(p, line);
    double error = 0.0;
    for (size_t i = 0; i < out_size; ++i) {
      const T* z = y.base + y.origin + to[k * out_size + i];
      error +=
          std::norm(Complex(z[0], out_width == 2 ? z[1] : T(0)) - expected[i]);
    }
    // Also false for NaN.
    if (!(sqrt(error) <= limit * sqrt(norm * n))) {
      fprintf(stderr, "transform %d: error %g, limit %g\n", static_cast<int>(k),
              sqrt(error / (norm * n)), limit);
      Fail(p, "wrong result");
    }
  }
}

int AnyInt(FuzzedDataProvider& data) {
  constexpr int kSpecial[] = {0,           -1,          INT_MIN, INT_MAX,
                              INT_MIN + 1, INT_MAX - 1, 1 << 30, 1 << 16,
                              46341,       -(1 << 30)};
  if (data.ConsumeBool()) return data.PickValueInArray(kSpecial);
  return data.ConsumeIntegral<int>();
}

Problem Decode(FuzzedDataProvider& data) {
  Problem p;
  p.kind = static_cast<Kind>(data.ConsumeIntegralInRange(0, 2));
  p.is_float = data.ConsumeBool();
  p.in_place = data.ConsumeBool();
  p.other_arrays = data.ConsumeBool();
  p.sign = data.ConsumeBool() ? HWYFFT_FORWARD : HWYFFT_BACKWARD;
  p.offset = data.ConsumeIntegralInRange<size_t>(0, 17);
  p.seed = data.ConsumeIntegral<uint16_t>();
  // 0 is also what is read after the end of the data: not a rare choice.
  const bool wild = data.ConsumeIntegralInRange(0, 7) == 7;
  const auto is_wild = [&] {
    return wild && data.ConsumeIntegralInRange(0, 2) == 2;
  };

  const int rank = data.ConsumeIntegralInRange(1, 5);
  constexpr int kLongest[] = {0, 5000, 260, 40, 12, 7};
  for (int d = 0; d < rank; ++d) {
    const int longest = data.ConsumeBool() ? 40 : kLongest[rank];
    p.n.push_back(is_wild() ? AnyInt(data)
                            : data.ConsumeIntegralInRange(
                                  1, std::min(longest, kLongest[rank])));
  }
  p.howmany = is_wild() ? AnyInt(data) : data.ConsumeIntegralInRange(0, 40);
  if (is_wild()) p.sign = AnyInt(data);
  p.flags = data.ConsumeBool() ? 0u : data.ConsumeIntegral<uint32_t>();

  p.default_layout = data.ConsumeBool();
  for (Layout* l : {&p.in, &p.out}) {
    const bool real = p.kind == (l == &p.in ? kR2c : kC2r);
    // The lines of this array, as nembed NULL means them.
    std::vector<int> n = p.n;
    if (p.kind != kC2c && n.back() >= 1) {
      const int half = n.back() / 2 + 1;
      if (!real) n.back() = half;
      if (real && p.in_place && half < INT_MAX / 2) n.back() = 2 * half;
    }
    int64_t size = 1;
    if (!p.default_layout) {
      l->has_nembed = data.ConsumeBool();
      if (l->has_nembed) {
        for (size_t d = 0; d < n.size(); ++d) {
          const int more = data.ConsumeIntegralInRange(-1, 6);
          l->nembed.push_back(d == 0 || is_wild()
                                  ? AnyInt(data)
                                  : static_cast<int>(std::min<int64_t>(
                                        int64_t{n[d]} + more, INT_MAX)));
        }
      }
    }
    for (size_t d = 0; d < n.size(); ++d) {
      const int64_t line = d > 0 && l->has_nembed ? l->nembed[d] : n[d];
      if (size < 1 << 24)
        size *= std::min<int64_t>(std::max<int64_t>(line, 1), 1 << 24);
    }
    const int count =
        static_cast<int>(std::min<int64_t>(std::max(p.howmany, 1), 1 << 24));
    const int whole = static_cast<int>(std::min<int64_t>(size, 1 << 24));
    if (p.default_layout) {
      l->dist = whole;
      continue;
    }
    switch (data.ConsumeIntegralInRange(0, 3)) {
      case 0:  // one after another
        l->dist = whole + data.ConsumeIntegralInRange(0, 3);
        break;
      case 1:  // interleaved
        l->stride = count + data.ConsumeIntegralInRange(0, 2);
        l->dist = 1;
        break;
      case 2: {  // both, with gaps
        const int gap = data.ConsumeIntegralInRange(1, 4);
        l->stride = gap;
        l->dist =
            static_cast<int>(std::min<int64_t>(int64_t{whole} * gap, INT_MAX));
        break;
      }
      default:
        l->stride = data.ConsumeIntegralInRange(-20, 20);
        l->dist = data.ConsumeIntegralInRange(-300, 300);
    }
    if (data.ConsumeIntegralInRange(0, 3) == 3) l->stride = -l->stride;
    if (data.ConsumeIntegralInRange(0, 3) == 3) l->dist = -l->dist;
    if (is_wild()) l->stride = AnyInt(data);
    if (is_wild()) l->dist = AnyInt(data);
  }
  return p;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* bytes, size_t size) {
  FuzzedDataProvider data(bytes, size);
  const Problem p = Decode(data);
  if (p.is_float) {
    Check<float>(p);
  } else {
    Check<double>(p);
  }
  return 0;
}
