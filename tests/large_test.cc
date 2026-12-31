// Arrays whose sizes and offsets do not fit into 32 bits.
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <string>
#include <thread>
#include <vector>

#include "doctest/doctest.h"
#include "double_double.h"
#include "test_util.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Large steps, in address space that is reserved without using memory. Only
// the pages with elements can be accessed.

class SparseMemory {
 public:
  explicit SparseMemory(size_t bytes) {
#ifdef _WIN32
    base_ = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
#else
    base_ = mmap(nullptr, bytes, PROT_NONE,
                 MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (base_ == MAP_FAILED) base_ = nullptr;
    bytes_ = bytes;
#endif
  }
  ~SparseMemory() {
    if (base_ == nullptr) return;
#ifdef _WIN32
    VirtualFree(base_, 0, MEM_RELEASE);
#else
    munmap(base_, bytes_);
#endif
  }
  SparseMemory(const SparseMemory&) = delete;
  SparseMemory& operator=(const SparseMemory&) = delete;

  // nullptr if there is not enough address space.
  void* base() const { return base_; }

  // Makes the pages with these bytes accessible; their contents are 0 at
  // first.
  bool Commit(size_t offset, size_t size) {
    char* p = static_cast<char*>(base_) + offset;
#ifdef _WIN32
    return VirtualAlloc(p, size, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t before = reinterpret_cast<uintptr_t>(p) % page;
    return mprotect(p - before, size + before, PROT_READ | PROT_WRITE) == 0;
#endif
  }

 private:
#ifndef _WIN32
  size_t bytes_;
#endif
  void* base_;
};

// The positions of all elements, transform by transform, from the one of
// element 0.
std::vector<int64_t> Positions(const std::vector<int>& n, int howmany,
                               const Layout& layout) {
  std::vector<int64_t> positions;
  int64_t size = 1;
  for (const int length : n) size *= length;
  for (int64_t k = 0; k < howmany; ++k) {
    for (int64_t i = 0; i < size; ++i) {
      int64_t position = k * layout.dist;
      int64_t step = layout.stride;
      int64_t rest = i;
      for (size_t d = n.size(); d-- > 0;) {
        position += rest % n[d] * step;
        rest /= n[d];
        step *= layout.nembed.empty() ? n[d] : layout.nembed[d];
      }
      positions.push_back(position);
    }
  }
  return positions;
}

enum class Kind { kC2c, kR2c, kC2r };

template <typename T>
typename Api<T>::Plan MakePlan(Kind kind, const std::vector<int>& n,
                               int howmany, const Layout& in_layout,
                               const Layout& out_layout, T* in, T* out) {
  using C = typename Api<T>::Complex;
  const int rank = static_cast<int>(n.size());
  const auto nembed = [](const Layout& layout) {
    return layout.nembed.empty() ? nullptr : layout.nembed.data();
  };
  const Layout& i = in_layout;
  const Layout& o = out_layout;
  C* complex_in = reinterpret_cast<C*>(in);
  C* complex_out = reinterpret_cast<C*>(out);
  switch (kind) {
    case Kind::kC2c:
      return Api<T>::PlanMany(rank, n.data(), howmany, complex_in, nembed(i),
                              i.stride, i.dist, complex_out, nembed(o),
                              o.stride, o.dist, HWYFFT_FORWARD,
                              HWYFFT_ESTIMATE);
    case Kind::kR2c:
      return Api<T>::PlanManyR2c(rank, n.data(), howmany, in, nembed(i),
                                 i.stride, i.dist, complex_out, nembed(o),
                                 o.stride, o.dist, HWYFFT_ESTIMATE);
    default:
      return Api<T>::PlanManyC2r(rank, n.data(), howmany, complex_in, nembed(i),
                                 i.stride, i.dist, out, nembed(o), o.stride,
                                 o.dist, HWYFFT_ESTIMATE);
  }
}

// Compares the transform between arrays with these layouts, of which one or
// both have large steps, with the one between compact arrays.
template <typename T>
void CheckSparse(Kind kind, const std::vector<int>& n, int howmany,
                 const Layout& in_layout, const Layout& out_layout,
                 bool in_place) {
  CAPTURE(static_cast<int>(kind));
  CAPTURE(n.size());
  CAPTURE(n.back());
  CAPTURE(in_layout.stride);
  CAPTURE(in_layout.dist);
  CAPTURE(out_layout.stride);
  CAPTURE(out_layout.dist);
  CAPTURE(in_place);
  std::vector<int> half_n = n;
  half_n.back() = n.back() / 2 + 1;
  const std::vector<int>& in_n = kind == Kind::kC2r ? half_n : n;
  const std::vector<int>& out_n = kind == Kind::kR2c ? half_n : n;
  const size_t in_width = kind == Kind::kR2c ? 1 : 2;
  const size_t out_width = kind == Kind::kC2r ? 1 : 2;
  const std::vector<int64_t> from = Positions(in_n, howmany, in_layout);
  const std::vector<int64_t> to = Positions(out_n, howmany, out_layout);

  // Compact.
  std::vector<T> x(from.size() * in_width);
  std::vector<T> expected(to.size() * out_width);
  Random random(x.size());
  for (T& v : x) v = static_cast<T>(random());
  Layout compact_in, compact_out;
  compact_in.dist = static_cast<int>(from.size()) / howmany;
  compact_out.dist = static_cast<int>(to.size()) / howmany;
  const auto compact = MakePlan<T>(kind, n, howmany, compact_in, compact_out,
                                   x.data(), expected.data());
  REQUIRE(compact != nullptr);
  Api<T>::Execute(compact);
  Api<T>::Destroy(compact);

  // In units of T.
  const auto lowest = [](const std::vector<int64_t>& v, size_t width) {
    return static_cast<int64_t>(width) * *std::min_element(v.begin(), v.end());
  };
  const auto end = [](const std::vector<int64_t>& v, size_t width) {
    return static_cast<int64_t>(width) *
           (*std::max_element(v.begin(), v.end()) + 1);
  };
  int64_t in_low = lowest(from, in_width);
  int64_t in_end = end(from, in_width);
  int64_t out_low = lowest(to, out_width);
  int64_t out_end = end(to, out_width);
  if (in_place) {
    in_low = out_low = std::min(in_low, out_low);
    in_end = out_end = std::max(in_end, out_end);
  }
  SparseMemory in_memory(static_cast<size_t>(in_end - in_low) * sizeof(T));
  SparseMemory out_memory(
      in_place ? 1 : static_cast<size_t>(out_end - out_low) * sizeof(T));
  if (in_memory.base() == nullptr || out_memory.base() == nullptr) {
    MESSAGE("not enough address space");
    return;
  }
  SparseMemory& target = in_place ? in_memory : out_memory;
  T* in = static_cast<T*>(in_memory.base()) - in_low;
  T* out = static_cast<T*>(target.base()) - out_low;
  bool committed = true;
  const auto commit = [&committed](SparseMemory& memory,
                                   const std::vector<int64_t>& positions,
                                   size_t width, int64_t low) {
    for (const int64_t p : positions) {
      const int64_t first = static_cast<int64_t>(width) * p - low;
      committed =
          committed && memory.Commit(static_cast<size_t>(first) * sizeof(T),
                                     width * sizeof(T));
    }
  };
  commit(in_memory, from, in_width, in_low);
  commit(target, to, out_width, out_low);
  REQUIRE(committed);

  for (size_t i = 0; i < x.size(); ++i) {
    in[static_cast<int64_t>(in_width) * from[i / in_width] +
       static_cast<int64_t>(i % in_width)] = x[i];
  }
  const auto plan =
      MakePlan<T>(kind, n, howmany, in_layout, out_layout, in, out);
  REQUIRE(plan != nullptr);
  Api<T>::Execute(plan);
  Api<T>::Destroy(plan);
  double error = 0.0;
  double norm = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const double v = out[static_cast<int64_t>(out_width) * to[i / out_width] +
                         static_cast<int64_t>(i % out_width)];
    error += (v - expected[i]) * (v - expected[i]);
    norm += static_cast<double>(expected[i]) * expected[i];
  }
  size_t size = 1;
  for (const int length : n) size *= static_cast<size_t>(length);
  CHECK(sqrt(error / norm) < 2.0 * kMaxError * ErrorUnit<T>(size));
}

TEST_CASE_TEMPLATE("large steps", T, float, double) {
  if constexpr (sizeof(void*) < 8) return;
  constexpr int kLarge = 2147483629;  // a prime just below 2^31
  for (const Kind kind : {Kind::kC2c, Kind::kR2c, Kind::kC2r}) {
    const auto check = [kind](const std::vector<int>& n, int howmany,
                              const Layout& layout, const Layout& compact) {
      CheckSparse<T>(kind, n, howmany, layout, compact, false);
      CheckSparse<T>(kind, n, howmany, compact, layout, false);
      CheckSparse<T>(kind, n, howmany, layout, layout, false);
      // Not the usual layout of real transforms in place, so that their
      // elements may be in the same place: only for one kind.
      if (kind == Kind::kC2c) {
        CheckSparse<T>(kind, n, howmany, layout, layout, true);
      }
    };
    // Blocks of lanes (12), Rader (37), and lines one by one (60, 139).
    for (const int n : {12, 37, 60, 139}) {
      for (const int sign : {1, -1}) {
        Layout compact;
        compact.dist = n;
        const int stride = sign * (kLarge / (n > 40 ? 8 : 1));
        check({n}, 1, {{}, stride, 0}, compact);
        check({n}, 9, {{}, stride, 1}, compact);
        check({n}, 9, {{}, stride, 1000}, compact);
        check({n}, 9, {{}, 1, sign * kLarge}, compact);
        check({n}, 9, {{}, -3, sign * kLarge}, compact);
      }
    }
    // The step along the first dimension does not fit into an int either.
    for (const std::vector<int>& n :
         {std::vector<int>{5, 12}, std::vector<int>{12, 60}}) {
      Layout compact;
      compact.dist = n[0] * n[1];
      check(n, 1, {{n[0], kLarge / 3}, 5, 0}, compact);
      check(n, 3, {{n[0], kLarge / 3}, -4, 1}, compact);
      check(n, 3, {{n[0], 70}, 1, kLarge}, compact);
    }
    Layout compact;
    compact.dist = 4 * 5 * 6;
    check({4, 5, 6}, 3, {{4, 50000, 60000}, 3, 1}, compact);
  }
}

// ---------------------------------------------------------------------------
// Large arrays: these tests need up to 64 GiB of memory and some minutes each,
// and only run with --no-skip. They compare all numbers with exact results.

struct LargeProblem {
  size_t n0;  // 1 for one dimension
  size_t n1;
  size_t howmany;
  bool interleaved;
};

// Splits [0, n) between threads and returns the sums of function(begin, end),
// which returns two numbers.
struct Sums {
  double error = 0.0;
  double norm = 0.0;
};
template <typename Function>
Sums Parallel(size_t n, const Function& function) {
  const size_t count = std::max(1u, std::thread::hardware_concurrency());
  std::vector<Sums> sums(count);
  std::vector<std::thread> threads;
  for (size_t t = 0; t < count; ++t) {
    threads.emplace_back([&, t] {
      sums[t] = function(n / count * t + std::min(t, n % count),
                         n / count * (t + 1) + std::min(t + 1, n % count));
    });
  }
  for (std::thread& thread : threads) thread.join();
  Sums sum;
  for (const Sums& s : sums) {
    sum.error += s.error;
    sum.norm += s.norm;
  }
  return sum;
}

struct Number {
  double re = 0.0;
  double im = 0.0;
};
Number operator*(const Number& a, const Number& b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// exp(-2 pi i k / n) for any k < n, as the product of numbers from two short
// tables: the exact function is too slow for so many.
class Roots {
 public:
  explicit Roots(size_t n) {
    const auto add = [n](std::vector<Number>& table, size_t k) {
      const ComplexDD root = UnitRootDD(k, n);
      table.push_back({root.re.hi, root.im.hi});
    };
    for (size_t k = 0; k < std::min(n, kSize); ++k) add(low_, k);
    for (size_t k = 0; k < n; k += kSize) add(high_, k);
  }
  Number operator()(size_t k) const {
    return high_[k / kSize] * low_[k % kSize];
  }

 private:
  static constexpr size_t kSize = 32768;
  std::vector<Number> low_, high_;
};

// An element that is not 0, different ones in different transforms, in the
// first half of the last dimension; k = 0: near its end.
size_t Peak0(const LargeProblem& p, size_t k) { return (k + 2) * 7919 % p.n0; }
size_t Peak1(const LargeProblem& p, size_t k) {
  const size_t half = (p.n1 + 1) / 2;
  if (half < 2) return 0;
  return half - 1 - k * 7919 % (half - 1);
}

// Calls function(k, i0, i1, position of the element in the array) for elements
// begin..end-1 of an array whose lines have `line` elements, and, with
// padding, a distance of `padded`.
template <typename Function>
void ForElements(const LargeProblem& p, size_t line, size_t padded,
                 size_t begin, size_t end, const Function& function) {
  size_t i1 = begin % line;
  size_t i0 = begin / line % p.n0;
  size_t k = begin / line / p.n0;
  for (size_t i = begin; i < end; ++i) {
    const size_t position = p.interleaved ? k + p.howmany * (i1 + padded * i0)
                                          : i1 + padded * (i0 + p.n0 * k);
    function(k, i0, i1, position);
    if (++i1 < line) continue;
    i1 = 0;
    if (++i0 < p.n0) continue;
    i0 = 0;
    ++k;
  }
}

// Writes the numbers value(k, i0, i1) to an array or compares it with them,
// multiplied by `scale`. `width` is 1 for real and 2 for complex numbers.
template <typename T, typename Value>
void Fill(const LargeProblem& p, T* x, size_t width, size_t line, size_t padded,
          const Value& value) {
  Parallel(p.howmany * p.n0 * line, [&](size_t begin, size_t end) {
    ForElements(p, line, padded, begin, end,
                [&](size_t k, size_t i0, size_t i1, size_t position) {
                  const Number v = value(k, i0, i1);
                  x[width * position] = static_cast<T>(v.re);
                  if (width == 2) x[2 * position + 1] = static_cast<T>(v.im);
                });
    return Sums();
  });
}

template <typename T, typename Value>
void Compare(const LargeProblem& p, const T* x, size_t width, size_t line,
             size_t padded, double scale, const Value& value) {
  const Sums sums =
      Parallel(p.howmany * p.n0 * line, [&](size_t begin, size_t end) {
        Sums s;
        ForElements(p, line, padded, begin, end,
                    [&](size_t k, size_t i0, size_t i1, size_t position) {
                      const Number v = value(k, i0, i1);
                      const double re = scale * v.re;
                      const double im = width == 2 ? scale * v.im : 0.0;
                      const double a = x[width * position] - re;
                      const double b =
                          width == 2 ? x[2 * position + 1] - im : 0.0;
                      s.error += a * a + b * b;
                      s.norm += re * re + im * im;
                    });
        return s;
      });
  const double error = sqrt(sums.error / sums.norm) / ErrorUnit<T>(p.n0 * p.n1);
  MESSAGE("error / (eps log2 N): ", error);
  CHECK(error < 2.0 * kMaxError);
}

template <typename T>
void CheckLarge(const LargeProblem& p, bool real) {
  using C = typename Api<T>::Complex;
  MESSAGE(std::string(real ? "real " : "complex "), p.n0, " x ", p.n1,
          ", howmany ", p.howmany, ", bytes per number ", sizeof(T));
  // In place.
  const size_t line = real ? p.n1 / 2 + 1 : p.n1;
  T* x = Api<T>::AllocReal(2 * line * p.n0 * p.howmany);
  REQUIRE_MESSAGE(x != nullptr, "not enough memory");
  C* z = reinterpret_cast<C*>(x);
  const int n[2] = {static_cast<int>(p.n0), static_cast<int>(p.n1)};
  const int rank = p.n0 == 1 ? 1 : 2;
  const int* lengths = n + 2 - rank;
  const int howmany = static_cast<int>(p.howmany);
  const int stride = p.interleaved ? howmany : 1;
  const int dist = p.interleaved ? 1 : static_cast<int>(line * p.n0);
  const int real_dist = p.interleaved ? 1 : 2 * dist;
  // Dimensions with one transform do not need a dist (it might not fit).
  const auto run = [&](bool forward) {
    typename Api<T>::Plan plan;
    if (!real) {
      plan = Api<T>::PlanMany(
          rank, lengths, howmany, z, nullptr, stride, dist, z, nullptr, stride,
          dist, forward ? HWYFFT_FORWARD : HWYFFT_BACKWARD, HWYFFT_ESTIMATE);
    } else if (forward) {
      plan = Api<T>::PlanManyR2c(rank, lengths, howmany, x, nullptr, stride,
                                 real_dist, z, nullptr, stride, dist,
                                 HWYFFT_ESTIMATE);
    } else {
      plan =
          Api<T>::PlanManyC2r(rank, lengths, howmany, z, nullptr, stride, dist,
                              x, nullptr, stride, real_dist, HWYFFT_ESTIMATE);
    }
    REQUIRE_MESSAGE(plan != nullptr, "not enough memory");
    Api<T>::Execute(plan);
    Api<T>::Destroy(plan);
  };
  const size_t real_width = real ? 1 : 2;
  const size_t padded = real ? 2 * line : line;
  const double scale = static_cast<double>(p.n0) * static_cast<double>(p.n1);

  // One peak, its transform, which is a wave, and back.
  const Roots roots0(p.n0);
  const Roots roots1(p.n1);
  const auto peak = [&p](size_t k, size_t i0, size_t i1) {
    return Number{i0 == Peak0(p, k) && i1 == Peak1(p, k) ? 1.0 : 0.0, 0.0};
  };
  const auto spectrum = [&](size_t k, size_t i0, size_t i1) {
    return roots0(Peak0(p, k) * i0 % p.n0) * roots1(Peak1(p, k) * i1 % p.n1);
  };
  Fill(p, x, real_width, p.n1, padded, peak);
  run(true);
  Compare(p, x, 2, line, line, 1.0, spectrum);
  run(false);
  Compare(p, x, real_width, p.n1, padded, scale, peak);

  // The same the other way round.
  if (real) {
    const auto wave = [&spectrum](size_t k, size_t i0, size_t i1) {
      return Number{2.0 * spectrum(k, i0, i1).re, 0.0};
    };
    Fill(p, x, 1, p.n1, padded, wave);
    run(true);
    Compare(p, x, 2, line, line, scale, peak);
    run(false);
    Compare(p, x, 1, p.n1, padded, scale, wave);
  }
  Api<T>::Free(x);
}

// Up to 24 GiB.
TEST_CASE("huge: 2^30 float" * doctest::skip()) {
  CheckLarge<float>({1, size_t{1} << 30, 1, false}, false);
}
TEST_CASE("huge: 2^29 double" * doctest::skip()) {
  CheckLarge<double>({1, size_t{1} << 29, 1, false}, false);
}
TEST_CASE("huge: two dimensions" * doctest::skip()) {
  CheckLarge<float>({32768, 65536, 1, false}, false);
}
TEST_CASE("huge: real two dimensions" * doctest::skip()) {
  CheckLarge<float>({32769, 65536, 1, false}, true);
}
// Up to 64 GiB.
TEST_CASE("huge: 15 x 2^27 float" * doctest::skip()) {
  CheckLarge<float>({1, size_t{15} << 27, 1, false}, false);
}
TEST_CASE("huge: real 15 x 2^27" * doctest::skip()) {
  CheckLarge<float>({1, size_t{15} << 27, 1, false}, true);
}
TEST_CASE("huge: prime length" * doctest::skip()) {
  CheckLarge<double>({1, 268435459, 1, false}, false);
}
TEST_CASE("huge: more than 2^32 numbers" * doctest::skip()) {
  CheckLarge<float>({1, 65536, 65537, false}, false);
}
TEST_CASE("huge: more than 2^32 numbers interleaved" * doctest::skip()) {
  CheckLarge<float>({1, 65537, 65536, true}, false);
}
TEST_CASE("huge: the largest batch" * doctest::skip()) {
  CheckLarge<float>({1, 2, 2147483647, false}, false);
}

}  // namespace
