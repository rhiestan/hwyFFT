// Helpers of the tests: the interface as a template, the reference transform
// and the comparison of a plan with it.
#ifndef HWYFFT_TESTS_TEST_UTIL_H_
#define HWYFFT_TESTS_TEST_UTIL_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "hwyfft/hwyfft.h"
#include "reference.h"

// The C interface for the real type T.
template <typename T>
struct Api;

#define HWYFFT_TEST_API(X, R)                                   \
  template <>                                                   \
  struct Api<R> {                                               \
    using Complex = X##_complex;                                \
    using Plan = X##_plan;                                      \
    static constexpr auto PlanMany = &X##_plan_many_dft;        \
    static constexpr auto Plan1d = &X##_plan_dft_1d;            \
    static constexpr auto Plan2d = &X##_plan_dft_2d;            \
    static constexpr auto Execute = &X##_execute;               \
    static constexpr auto ExecuteDft = &X##_execute_dft;        \
    static constexpr auto PlanManyR2c = &X##_plan_many_dft_r2c; \
    static constexpr auto PlanManyC2r = &X##_plan_many_dft_c2r; \
    static constexpr auto Plan1dR2c = &X##_plan_dft_r2c_1d;     \
    static constexpr auto Plan2dR2c = &X##_plan_dft_r2c_2d;     \
    static constexpr auto Plan1dC2r = &X##_plan_dft_c2r_1d;     \
    static constexpr auto Plan2dC2r = &X##_plan_dft_c2r_2d;     \
    static constexpr auto ExecuteR2c = &X##_execute_dft_r2c;    \
    static constexpr auto ExecuteC2r = &X##_execute_dft_c2r;    \
    static constexpr auto Destroy = &X##_destroy_plan;          \
    static constexpr auto Malloc = &X##_malloc;                 \
    static constexpr auto AllocReal = &X##_alloc_real;          \
    static constexpr auto AllocComplex = &X##_alloc_complex;    \
    static constexpr auto Free = &X##_free;                     \
  };
HWYFFT_TEST_API(hwyfft, double)
HWYFFT_TEST_API(hwyfftf, float)
#undef HWYFFT_TEST_API

// Pseudo-random numbers in [-1, 1) that float represents exactly.
class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15u + 1) {}
  double operator()();

 private:
  uint64_t state_;
};

// The errors of the tests are relative root mean square errors divided by
// this, and must be below kMaxError.
template <typename T>
double ErrorUnit(size_t n);
extern const double kMaxError;

// One of the two inputs that the tests use for transforms with the lengths n,
// and its transform by the definition (forward; compact, row-major).
struct Reference {
  std::vector<ComplexDD> input;
  std::vector<ComplexDD> output;
};
const Reference& GetReference(const std::vector<int>& n, int which);

struct Layout {
  std::vector<int> nembed;  // empty: NULL
  int stride = 1;
  int dist = 0;  // 0: compact
};

struct Problem {
  std::vector<int> n;
  int howmany = 1;
  Layout in, out;
  int sign = HWYFFT_FORWARD;
  bool in_place = false;
  // Distance of the arrays from an aligned address, in units of T.
  size_t offset = 0;
  unsigned flags = HWYFFT_ESTIMATE;
};

// Makes a plan for the problem and checks that planning leaves the arrays
// alone, that the results of execute and of execute_dft on other arrays
// agree with the reference, and that nothing else is written.
template <typename T>
void CheckProblem(const Problem& problem);

// The same for real transforms: r2c with the sign HWYFFT_FORWARD, c2r with
// HWYFFT_BACKWARD.
template <typename T>
void CheckRealProblem(const Problem& problem);

// The largest error seen by CheckProblem and CheckRealProblem.
template <typename T>
double& WorstError();

#endif  // HWYFFT_TESTS_TEST_UTIL_H_
