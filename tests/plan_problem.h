// Plans of all kinds behind one interface, for the tests of memory and
// threads. These compare results with each other, bit by bit; whether they
// are right is checked by hwyfft_tests.
#ifndef HWYFFT_TESTS_PLAN_PROBLEM_H_
#define HWYFFT_TESTS_PLAN_PROBLEM_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <random>
#include <vector>

#include "hwyfft/hwyfft.h"

enum class PlanKind { kC2c, kR2c, kC2r };

struct PlanProblem {
  PlanKind kind = PlanKind::kC2c;
  std::vector<int> n;
  int howmany = 1;
  bool in_place = false;
  // Whether the transforms of the batch are interleaved, or one after another.
  bool in_interleaved = false;
  bool out_interleaved = false;
};

// A plan of either precision. T is float or double.
template <typename T>
struct PlanApi;

#define HWYFFT_TEST_PLAN_API(X, R)                                   \
  template <>                                                        \
  struct PlanApi<R> {                                                \
    using Plan = X##_plan;                                           \
    using C = X##_complex;                                           \
    static constexpr auto C2c = &X##_plan_many_dft;                  \
    static constexpr auto R2c = &X##_plan_many_dft_r2c;              \
    static constexpr auto C2r = &X##_plan_many_dft_c2r;              \
    static constexpr auto Execute = &X##_execute;                    \
    static constexpr auto Destroy = &X##_destroy_plan;               \
    static constexpr auto AllocReal = &X##_alloc_real;               \
    static constexpr auto AllocComplex = &X##_alloc_complex;         \
    static constexpr auto Malloc = &X##_malloc;                      \
    static void ExecuteOn(PlanKind kind, Plan plan, R* in, R* out) { \
      if (kind == PlanKind::kC2c) {                                  \
        X##_execute_dft(plan, reinterpret_cast<C*>(in),              \
                        reinterpret_cast<C*>(out));                  \
      } else if (kind == PlanKind::kR2c) {                           \
        X##_execute_dft_r2c(plan, in, reinterpret_cast<C*>(out));    \
      } else {                                                       \
        X##_execute_dft_c2r(plan, reinterpret_cast<C*>(in), out);    \
      }                                                              \
    }                                                                \
  }
HWYFFT_TEST_PLAN_API(hwyfft, double);
HWYFFT_TEST_PLAN_API(hwyfftf, float);
#undef HWYFFT_TEST_PLAN_API

// The size of the arrays, in units of T: enough for the input and the output.
inline size_t ArraySize(const PlanProblem& p) {
  size_t size = 2 * static_cast<size_t>(p.howmany);
  for (const int n : p.n) size *= static_cast<size_t>(n);
  // Real lines may be padded.
  if (p.kind != PlanKind::kC2c) {
    size = size / static_cast<size_t>(p.n.back()) *
           static_cast<size_t>(p.n.back() / 2 + 1);
  }
  return size;
}

template <typename T>
typename PlanApi<T>::Plan MakePlan(const PlanProblem& p, T* in, T* out) {
  using Api = PlanApi<T>;
  using C = typename Api::C;
  const int rank = static_cast<int>(p.n.size());
  const int* n = p.n.data();
  // The distances of the transforms, one after another.
  int complex_dist = 1;
  for (const int length : p.n) complex_dist *= length;
  int real_dist = complex_dist;
  if (p.kind != PlanKind::kC2c) {
    complex_dist = complex_dist / p.n.back() * (p.n.back() / 2 + 1);
    if (p.in_place) real_dist = 2 * complex_dist;
  }
  const int in_dist = p.in_interleaved           ? 1
                      : p.kind == PlanKind::kR2c ? real_dist
                                                 : complex_dist;
  const int out_dist = p.out_interleaved          ? 1
                       : p.kind == PlanKind::kC2r ? real_dist
                                                  : complex_dist;
  const int in_stride = p.in_interleaved ? p.howmany : 1;
  const int out_stride = p.out_interleaved ? p.howmany : 1;
  C* complex_in = reinterpret_cast<C*>(in);
  C* complex_out = reinterpret_cast<C*>(out);
  switch (p.kind) {
    case PlanKind::kC2c:
      return Api::C2c(rank, n, p.howmany, complex_in, nullptr, in_stride,
                      in_dist, complex_out, nullptr, out_stride, out_dist,
                      HWYFFT_FORWARD, HWYFFT_ESTIMATE);
    case PlanKind::kR2c:
      return Api::R2c(rank, n, p.howmany, in, nullptr, in_stride, in_dist,
                      complex_out, nullptr, out_stride, out_dist,
                      HWYFFT_ESTIMATE);
    default:
      return Api::C2r(rank, n, p.howmany, complex_in, nullptr, in_stride,
                      in_dist, out, nullptr, out_stride, out_dist,
                      HWYFFT_ESTIMATE);
  }
}

// The input and output arrays of a problem. In place, they are the same.
template <typename T>
struct PlanArrays {
  explicit PlanArrays(const PlanProblem& p)
      : in_place(p.in_place), x(ArraySize(p)), y(in_place ? 0 : x.size()) {
    Fill();
  }
  // Sets the input, always to the same numbers, and clears the output.
  void Fill() {
    std::minstd_rand random(static_cast<unsigned>(x.size()));
    for (T& v : x) v = static_cast<T>(random() % 2048) / T{1024} - T{1};
    std::fill(y.begin(), y.end(), T{0});
  }
  T* in() { return x.data(); }
  T* out() { return in_place ? x.data() : y.data(); }
  const std::vector<T>& result() const { return in_place ? x : y; }

  bool in_place;
  std::vector<T> x, y;
};

template <typename T>
bool SameBits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// One dimension is at most `max_length` long, of several ones each at most 101.
inline PlanProblem RandomPlanProblem(std::minstd_rand& random, int max_length) {
  const auto pick = [&random](const std::vector<int>& values) {
    return values[random() / 7 % values.size()];
  };
  PlanProblem p;
  p.kind = static_cast<PlanKind>(pick({0, 1, 2}));
  const int rank = pick({1, 1, 1, 2, 2, 3});
  std::vector<int> lengths = {1,   5,    16,   60,   101,  139, 167,
                              256, 1000, 1009, 2018, 4096, 5003};
  while (lengths.back() > max_length) lengths.pop_back();
  for (int d = 0; d < rank; ++d) {
    // Of all algorithms: direct kernels, Rader, Bluestein, and split lines.
    p.n.push_back(rank == 1   ? pick(lengths)
                  : rank == 2 ? pick({1, 7, 16, 37, 47, 64, 90, 101})
                              : pick({2, 3, 8, 15, 37}));
  }
  p.howmany = pick({1, 1, 2, 3, 8, 17});
  p.in_place = pick({0, 1}) == 1;
  p.in_interleaved = pick({0, 1}) == 1;
  p.out_interleaved = pick({0, 1}) == 1;
  return p;
}

#endif  // HWYFFT_TESTS_PLAN_PROBLEM_H_
