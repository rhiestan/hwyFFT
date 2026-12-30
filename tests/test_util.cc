#include "test_util.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include <utility>

#include "doctest/doctest.h"

const double kMaxError = 1.0;

double Random::operator()() {
  // xorshift64*
  state_ ^= state_ >> 12;
  state_ ^= state_ << 25;
  state_ ^= state_ >> 27;
  const uint64_t bits = (state_ * 0x2545F4914F6CDD1Du) >> 40;  // 24 bits
  return static_cast<double>(bits) / 8388608.0 - 1.0;
}

template <typename T>
double ErrorUnit(size_t n) {
  return static_cast<double>(std::numeric_limits<T>::epsilon()) *
         std::max(1.0, log2(static_cast<double>(n)));
}
template double ErrorUnit<float>(size_t);
template double ErrorUnit<double>(size_t);

namespace {

size_t Product(const std::vector<int>& n) {
  size_t product = 1;
  for (const int length : n) product *= static_cast<size_t>(length);
  return product;
}

// The layout with the default values filled in, for one array.
struct Indexer {
  Indexer(const std::vector<int>& lengths, int howmany, const Layout& layout)
      : n(lengths), steps(lengths.size()) {
    ptrdiff_t step = layout.stride;
    for (size_t d = n.size(); d-- > 0;) {
      steps[d] = step;
      step *= layout.nembed.empty() ? n[d] : layout.nembed[d];
    }
    dist = layout.dist != 0 ? layout.dist : static_cast<int>(step);
    ptrdiff_t low = 0, high = 0;
    const auto extend = [&](ptrdiff_t last) {
      (last < 0 ? low : high) += last;
    };
    for (size_t d = 0; d < n.size(); ++d) extend((n[d] - 1) * steps[d]);
    extend(static_cast<ptrdiff_t>(howmany - 1) * dist);
    origin = -low;
    size = static_cast<size_t>(high - low + 1);
  }

  // Position in the array of element `index` (in row-major order) of
  // transform k.
  size_t operator()(size_t index, int k) const {
    ptrdiff_t position = origin + static_cast<ptrdiff_t>(k) * dist;
    for (size_t d = n.size(); d-- > 0;) {
      const size_t length = static_cast<size_t>(n[d]);
      position += static_cast<ptrdiff_t>(index % length) * steps[d];
      index /= length;
    }
    return static_cast<size_t>(position);
  }

  std::vector<int> n;
  std::vector<ptrdiff_t> steps;
  int dist;
  ptrdiff_t origin;  // position of the element with index 0
  size_t size;       // in complex numbers
};

// An array of complex numbers at a given offset from an aligned address,
// filled with a value that must survive where nothing is to be written.
template <typename T>
class TestArray {
 public:
  static constexpr T kFill = T(12345.5);

  TestArray(size_t size, size_t offset)
      : base_(Api<T>::AllocReal(2 * size + offset)),
        data_(base_ + offset),
        size_(size) {
    REQUIRE(base_ != nullptr);
    std::fill(data_, data_ + 2 * size_, kFill);
  }
  ~TestArray() { Api<T>::Free(base_); }
  TestArray(const TestArray&) = delete;
  TestArray& operator=(const TestArray&) = delete;

  T* operator[](size_t i) { return data_ + 2 * i; }
  typename Api<T>::Complex* Pointer(ptrdiff_t origin) {
    return reinterpret_cast<typename Api<T>::Complex*>(data_ + 2 * origin);
  }
  std::vector<T> Contents() const { return {data_, data_ + 2 * size_}; }

 private:
  T* base_;
  T* data_;
  size_t size_;
};

// Multiplies by a number that depends on the transform in the batch, without
// rounding errors: 2^a i^b.
ComplexDD Scale(const ComplexDD& z, int k) {
  const double f = static_cast<double>(1 << (k % 3));
  const DD re = {z.re.hi * f, z.re.lo * f};
  const DD im = {z.im.hi * f, z.im.lo * f};
  switch (k % 4) {
    case 0:
      return {re, im};
    case 1:
      return {-im, re};
    case 2:
      return {-re, -im};
    default:
      return {im, -re};
  }
}

std::string Describe(const Problem& p) {
  std::string s = "n =";
  const auto add = [&s](const char* name, long long value) {
    s += name + std::to_string(value);
  };
  for (const int n : p.n) add(" ", n);
  add(", howmany ", p.howmany);
  for (const Layout* layout : {&p.in, &p.out}) {
    add(layout == &p.in ? ", in: stride " : ", out: stride ", layout->stride);
    add(" dist ", layout->dist);
    if (!layout->nembed.empty()) s += " nembed";
    for (const int n : layout->nembed) add(" ", n);
  }
  add(", sign ", p.sign);
  add(", offset ", static_cast<long long>(p.offset));
  if (p.in_place) s += ", in place";
  return s;
}

}  // namespace

const Reference& GetReference(const std::vector<int>& n, int which) {
  static std::map<std::pair<std::vector<int>, int>, Reference> references;
  Reference& r = references[{n, which}];
  if (!r.input.empty()) return r;
  const size_t size = Product(n);
  Random random(size + 1000003u * static_cast<unsigned>(which));
  for (size_t i = 0; i < size; ++i) {
    const double re = random();
    const double im = random();
    r.input.push_back({{re, 0.0}, {im, 0.0}});
  }
  r.output = r.input;
  size_t step = 1;
  for (size_t d = n.size(); d-- > 0;) {
    const size_t length = static_cast<size_t>(n[d]);
    for (size_t i = 0; i < size; ++i) {
      if (i / step % length == 0) DirectDft(&r.output[i], length, step);
    }
    step *= length;
  }
  return r;
}

template <typename T>
double& WorstError() {
  static double worst = 0.0;
  return worst;
}
template double& WorstError<float>();
template double& WorstError<double>();

template <typename T>
void CheckProblem(const Problem& p) {
  const std::string description = Describe(p);
  CAPTURE(description);
  const size_t size = Product(p.n);
  const Indexer in_index(p.n, p.howmany, p.in);
  const Indexer out_index(p.n, p.howmany, p.out);

  // In place, the origins must be at the same place.
  const ptrdiff_t origin = std::max(in_index.origin, out_index.origin);
  const ptrdiff_t in_origin = p.in_place ? origin : in_index.origin;
  const ptrdiff_t out_origin = p.in_place ? origin : out_index.origin;
  const size_t in_shift = static_cast<size_t>(in_origin - in_index.origin);
  const size_t out_shift = static_cast<size_t>(out_origin - out_index.origin);
  const size_t in_size = in_index.size + in_shift;
  const size_t out_size = out_index.size + out_shift;
  const size_t both = std::max(in_size, out_size);

  TestArray<T> in(p.in_place ? both : in_size, p.offset);
  TestArray<T> separate_out(p.in_place ? 1 : out_size, p.offset);
  TestArray<T>& out = p.in_place ? in : separate_out;

  const auto pointer = [](const std::vector<int>& v) {
    return v.empty() ? nullptr : v.data();
  };
  const std::vector<T> before = in.Contents();
  const auto plan = Api<T>::PlanMany(
      static_cast<int>(p.n.size()), p.n.data(), p.howmany,
      in.Pointer(in_origin), pointer(p.in.nembed), p.in.stride, in_index.dist,
      out.Pointer(out_origin), pointer(p.out.nembed), p.out.stride,
      out_index.dist, p.sign, p.flags);
  REQUIRE(plan != nullptr);
  // Bitwise, here and below: these numbers must not have been touched.
  CHECK(in.Contents() == before);
  CHECK(out.Contents() ==
        std::vector<T>(out.Contents().size(), TestArray<T>::kFill));

  const auto check = [&](TestArray<T>& x, TestArray<T>& y, bool execute_dft) {
    for (int k = 0; k < p.howmany; ++k) {
      const Reference& reference = GetReference(p.n, k % 2);
      for (size_t i = 0; i < size; ++i) {
        const ComplexDD z = Scale(reference.input[i], k);
        T* to = x[in_index(i, k) + in_shift];
        to[0] = static_cast<T>(z.re.hi);
        to[1] = static_cast<T>(z.im.hi);
      }
    }
    // What must be in the output array where the transform does not write.
    std::vector<T> expected = y.Contents();
    const std::vector<T> input = x.Contents();
    if (execute_dft) {
      Api<T>::ExecuteDft(plan, x.Pointer(in_origin), y.Pointer(out_origin));
    } else {
      Api<T>::Execute(plan);
    }

    for (int k = 0; k < p.howmany; ++k) {
      const Reference& reference = GetReference(p.n, k % 2);
      double error = 0.0;
      double norm = 0.0;
      for (size_t i = 0; i < size; ++i) {
        // The backward transform is the forward one with the frequencies
        // negated.
        size_t from = i;
        if (p.sign == HWYFFT_BACKWARD) {
          from = 0;
          size_t rest = i;
          size_t step = 1;
          for (size_t d = p.n.size(); d-- > 0;) {
            const size_t length = static_cast<size_t>(p.n[d]);
            from += (length - rest % length) % length * step;
            rest /= length;
            step *= length;
          }
        }
        const ComplexDD z = Scale(reference.output[from], k);
        const size_t position = out_index(i, k) + out_shift;
        const T* result = y[position];
        const double re = (z.re - DD{static_cast<double>(result[0]), 0.0}).hi;
        const double im = (z.im - DD{static_cast<double>(result[1]), 0.0}).hi;
        error += re * re + im * im;
        norm += z.re.hi * z.re.hi + z.im.hi * z.im.hi;
        expected[2 * position] = result[0];
        expected[2 * position + 1] = result[1];
      }
      const double relative = sqrt(error / norm) / ErrorUnit<T>(size);
      // Also false for NaN.
      CHECK_MESSAGE(relative < kMaxError, "transform ", k, " of the batch");
      WorstError<T>() = std::max(WorstError<T>(), relative);
    }
    CHECK_MESSAGE(y.Contents() == expected, "written outside of the output");
    if (&x != &y) CHECK_MESSAGE(x.Contents() == input, "input modified");
  };

  check(in, out, false);
  // Other arrays, with another alignment.
  const size_t offset = p.offset + 1;
  TestArray<T> in2(p.in_place ? both : in_size, offset);
  TestArray<T> out2(p.in_place ? 1 : out_size, offset);
  check(in2, p.in_place ? in2 : out2, true);
  Api<T>::Destroy(plan);
}
template void CheckProblem<float>(const Problem&);
template void CheckProblem<double>(const Problem&);

namespace {

// Real input for transforms with the lengths n and its whole spectrum.
const Reference& GetRealReference(const std::vector<int>& n, int which) {
  static std::map<std::pair<std::vector<int>, int>, Reference> references;
  Reference& r = references[{n, which}];
  if (!r.input.empty()) return r;
  const size_t size = Product(n);
  Random random(size + 2000003u * static_cast<unsigned>(which + 1));
  for (size_t i = 0; i < size; ++i) r.input.push_back({{random(), 0.0}, {}});
  r.output = r.input;
  size_t step = 1;
  for (size_t d = n.size(); d-- > 0;) {
    const size_t length = static_cast<size_t>(n[d]);
    for (size_t i = 0; i < size; ++i) {
      if (i / step % length == 0) DirectDft(&r.output[i], length, step);
    }
    step *= length;
  }
  return r;
}

// Like TestArray, but of real numbers.
template <typename T>
struct RealTestArray {
  RealTestArray(size_t size, size_t offset)
      : base(Api<T>::AllocReal(size + offset)),
        data(base + offset),
        count(size) {
    REQUIRE(base != nullptr);
    std::fill(data, data + count, TestArray<T>::kFill);
  }
  ~RealTestArray() { Api<T>::Free(base); }
  RealTestArray(const RealTestArray&) = delete;
  RealTestArray& operator=(const RealTestArray&) = delete;
  std::vector<T> Contents() const { return {data, data + count}; }

  T* base;
  T* data;
  size_t count;
};

}  // namespace

template <typename T>
void CheckRealProblem(const Problem& p) {
  using Complex = typename Api<T>::Complex;
  const bool to_real = p.sign == HWYFFT_BACKWARD;
  const std::string description = (to_real ? "c2r, " : "r2c, ") + Describe(p);
  CAPTURE(description);

  std::vector<int> half_n = p.n;
  half_n.back() = p.n.back() / 2 + 1;
  Layout real_layout = to_real ? p.out : p.in;
  const Layout& complex_layout = to_real ? p.in : p.out;
  const bool real_default = real_layout.nembed.empty();
  if (p.in_place && real_default) {
    real_layout.nembed = p.n;
    real_layout.nembed.back() = 2 * half_n.back();
  }
  const Indexer real(p.n, p.howmany, real_layout);
  const Indexer complex(half_n, p.howmany, complex_layout);
  const size_t real_size = Product(p.n);
  const size_t half_size = Product(half_n);

  // In units of T. In place, the origins must be at the same place.
  size_t real_shift = 0;
  size_t complex_shift = 0;
  if (p.in_place) {
    const size_t a = static_cast<size_t>(real.origin);
    const size_t b = 2 * static_cast<size_t>(complex.origin);
    real_shift = std::max(a, b) - a;
    complex_shift = std::max(a, b) - b;
  }
  const size_t real_total = real.size + real_shift;
  const size_t complex_total = 2 * complex.size + complex_shift;
  const size_t both = std::max(real_total, complex_total);

  const auto run = [&](size_t offset, bool other_arrays) {
    RealTestArray<T> x(p.in_place ? both
                       : to_real  ? complex_total
                                  : real_total,
                       offset);
    RealTestArray<T> separate(p.in_place ? 1
                              : to_real  ? real_total
                                         : complex_total,
                              offset);
    RealTestArray<T>& y = p.in_place ? x : separate;
    T* real_data = to_real ? y.data : x.data;
    T* complex_data = to_real ? x.data : y.data;
    T* real_pointer = real_data + real_shift + static_cast<size_t>(real.origin);
    Complex* complex_pointer = reinterpret_cast<Complex*>(
        complex_data + complex_shift + 2 * static_cast<size_t>(complex.origin));

    // For execute_dft, the plan is made for other arrays, of which only the
    // addresses matter.
    std::vector<T> dummy(2);
    T* plan_real = other_arrays ? dummy.data() : real_pointer;
    Complex* plan_complex =
        other_arrays
            ? reinterpret_cast<Complex*>(dummy.data() + (p.in_place ? 0 : 1))
            : complex_pointer;
    const int rank = static_cast<int>(p.n.size());
    const int* real_nembed = real_default ? nullptr : real_layout.nembed.data();
    const int* complex_nembed =
        complex_layout.nembed.empty() ? nullptr : complex_layout.nembed.data();
    const auto plan =
        to_real
            ? Api<T>::PlanManyC2r(rank, p.n.data(), p.howmany, plan_complex,
                                  complex_nembed, complex_layout.stride,
                                  complex.dist, plan_real, real_nembed,
                                  real_layout.stride, real.dist, p.flags)
            : Api<T>::PlanManyR2c(rank, p.n.data(), p.howmany, plan_real,
                                  real_nembed, real_layout.stride, real.dist,
                                  plan_complex, complex_nembed,
                                  complex_layout.stride, complex.dist, p.flags);
    REQUIRE(plan != nullptr);
    for (const RealTestArray<T>* array : {&x, &y}) {
      CHECK(array->Contents() ==
            std::vector<T>(array->count, TestArray<T>::kFill));
    }

    const auto real_at = [&](size_t i, int k) {
      return real(i, k) + real_shift;
    };
    const auto complex_at = [&](size_t i, int k) {
      return 2 * complex(i, k) + complex_shift;
    };
    const auto factor = [](int k) {
      return static_cast<double>(1 << (k % 3)) * (k % 2 == 0 ? 1.0 : -1.0);
    };
    // The number of the element of the whole spectrum for one of the half.
    const auto whole = [&](size_t i) {
      const size_t row = static_cast<size_t>(half_n.back());
      return i / row * static_cast<size_t>(p.n.back()) + i % row;
    };
    for (int k = 0; k < p.howmany; ++k) {
      const Reference& reference = GetRealReference(p.n, k % 2);
      if (to_real) {
        for (size_t i = 0; i < half_size; ++i) {
          const ComplexDD& z = reference.output[whole(i)];
          T* to = x.data + complex_at(i, k);
          to[0] = static_cast<T>(factor(k) * z.re.hi);
          to[1] = static_cast<T>(factor(k) * z.im.hi);
        }
        // Must be ignored.
        x.data[complex_at(0, k) + 1] = T(77);
      } else {
        for (size_t i = 0; i < real_size; ++i) {
          x.data[real_at(i, k)] =
              static_cast<T>(factor(k) * reference.input[i].re.hi);
        }
      }
    }
    std::vector<T> expected = y.Contents();
    const std::vector<T> input = x.Contents();
    if (!other_arrays) {
      Api<T>::Execute(plan);
    } else if (to_real) {
      Api<T>::ExecuteC2r(plan, complex_pointer, real_pointer);
    } else {
      Api<T>::ExecuteR2c(plan, real_pointer, complex_pointer);
    }

    for (int k = 0; k < p.howmany; ++k) {
      const Reference& reference = GetRealReference(p.n, k % 2);
      double error = 0.0;
      double norm = 0.0;
      const auto compare = [&](double value, size_t position) {
        const double e = static_cast<double>(y.data[position]) - value;
        error += e * e;
        norm += value * value;
        expected[position] = y.data[position];
      };
      if (to_real) {
        const double scale = factor(k) * static_cast<double>(real_size);
        for (size_t i = 0; i < real_size; ++i) {
          compare(scale * reference.input[i].re.hi, real_at(i, k));
        }
      } else {
        for (size_t i = 0; i < half_size; ++i) {
          const ComplexDD& z = reference.output[whole(i)];
          compare(factor(k) * z.re.hi, complex_at(i, k));
          compare(factor(k) * z.im.hi, complex_at(i, k) + 1);
        }
        // The sum of real numbers; in more dimensions there may be rounding.
        if (p.n.size() == 1) CHECK(y.data[complex_at(0, k) + 1] == T(0));
      }
      const double relative = sqrt(error / norm) / ErrorUnit<T>(real_size);
      CHECK_MESSAGE(relative < kMaxError, "transform ", k, " of the batch");
      WorstError<T>() = std::max(WorstError<T>(), relative);
    }
    CHECK_MESSAGE(y.Contents() == expected, "written outside of the output");
    if (&x != &y) CHECK_MESSAGE(x.Contents() == input, "input modified");
    Api<T>::Destroy(plan);
  };
  run(p.offset, false);
  run(p.offset + 1, true);
}
template void CheckRealProblem<float>(const Problem&);
template void CheckRealProblem<double>(const Problem&);
