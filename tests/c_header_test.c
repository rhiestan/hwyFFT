/* The header in C, with C's own complex type where there is one. */
#ifndef _MSC_VER
#include <complex.h>
#endif

#include "hwyfft/hwyfft.h"

int main(void) {
#ifndef _MSC_VER
  double _Complex x[2] = {1.0, 2.0 * _Complex_I};
  double _Complex y[2];
  hwyfft_plan plan =
      hwyfft_plan_dft_1d(2, x, y, HWYFFT_FORWARD, HWYFFT_MEASURE);
  if (plan == NULL) return 77;
  hwyfft_execute(plan);
  hwyfft_destroy_plan(plan);
  return !(creal(y[0]) == 1.0 && cimag(y[0]) == 2.0 && creal(y[1]) == 1.0 &&
           cimag(y[1]) == -2.0);
#else
  hwyfft_complex x[2] = {{1.0, 0.0}, {0.0, 2.0}};
  hwyfft_complex y[2];
  hwyfft_plan plan =
      hwyfft_plan_dft_1d(2, x, y, HWYFFT_FORWARD, HWYFFT_MEASURE);
  if (plan == NULL) return 77;
  hwyfft_execute(plan);
  hwyfft_destroy_plan(plan);
  return !(y[0][0] == 1.0 && y[0][1] == 2.0 && y[1][0] == 1.0 &&
           y[1][1] == -2.0);
#endif
}
