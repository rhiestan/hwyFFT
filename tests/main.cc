// The main program of the tests.
#define DOCTEST_CONFIG_IMPLEMENT
#include <stdio.h>

#include "doctest/doctest.h"
#include "test_util.h"

int main(int argc, char** argv) {
  // With HWYFFT_TARGET set to a target that this CPU or this build does not
  // have there are no plans, and nothing to test. (With one that it has, only
  // that one is used.)
  const hwyfft_plan plan =
      hwyfft_plan_dft_1d(4, nullptr, nullptr, HWYFFT_FORWARD, HWYFFT_ESTIMATE);
  if (plan == nullptr) {
    printf("No plan for N = 4: SIMD target not available\n");
    return 77;
  }
  hwyfft_destroy_plan(plan);

  doctest::Context context(argc, argv);
  const int result = context.run();
  printf("Largest error / (eps log2 N): float %.3f, double %.3f\n",
         WorstError<float>(), WorstError<double>());
  return result;
}
