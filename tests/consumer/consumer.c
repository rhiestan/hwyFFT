/* Uses an installed hwyFFT. */
#include <hwyfft/hwyfft.h>
#include <stdio.h>

int main(void) {
  hwyfftf_complex x[3] = {{1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}};
  hwyfftf_plan plan =
      hwyfftf_plan_dft_1d(3, x, x, HWYFFT_BACKWARD, HWYFFT_ESTIMATE);
  if (plan == NULL) return 1;
  hwyfftf_execute(plan);
  hwyfftf_destroy_plan(plan);
  printf("%g %g\n", (double)x[0][0], (double)x[0][1]);
  return x[0][0] != 3.0f || x[0][1] != 0.0f;
}
