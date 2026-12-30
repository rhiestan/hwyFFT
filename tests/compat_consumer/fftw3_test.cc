// A program written for FFTW3 that uses hwyFFT through the compatibility
// package. It builds the names by token pasting, as numerical libraries do
// that are compiled once per precision.
#include <fftw3.h>
#include <math.h>
#include <stdio.h>

#include <initializer_list>
#include <type_traits>

#define PASTE_DOUBLE(x) fftw_##x
#define PASTE_FLOAT(x) fftwf_##x
#define INDIRECT(x) PASTE_DOUBLE(x)
#define EXECUTE INDIRECT(execute)

static_assert(std::is_same_v<fftw_complex, double[2]>);
static_assert(std::is_same_v<fftwf_complex, float[2]>);
static_assert(FFTW_FORWARD == -1 && FFTW_BACKWARD == 1);
static_assert(FFTW_MEASURE == 0 && FFTW_ESTIMATE == 64);

#define DEFINE_TEST(NAME, X)                                                   \
  static int NAME() {                                                          \
    const int n = 12;                                                          \
    X(complex)* a = X(alloc_complex)(n);                                       \
    X(complex)* b =                                                            \
        static_cast<X(complex)*>(X(malloc)(sizeof(X(complex)) * n));           \
    X(plan) p = X(plan_dft_1d)(n, a, b, FFTW_FORWARD, FFTW_ESTIMATE);          \
    X(plan)                                                                    \
    q = X(plan_many_dft)(1, &n, 1, b, nullptr, 1, n, b, nullptr, 1, n,         \
                         FFTW_BACKWARD, FFTW_MEASURE);                         \
    X(plan) r = X(plan_dft_2d)(3, 4, a, b, FFTW_FORWARD, FFTW_PATIENT);        \
    if (p == nullptr || q == nullptr || r == nullptr) return 1;                \
    for (int i = 0; i < n; ++i) {                                              \
      a[i][0] = static_cast<X##_REAL>(i);                                      \
      a[i][1] = 1;                                                             \
    }                                                                          \
    X(execute)(p);                                                             \
    X(execute_dft)(q, b, b);                                                   \
    int failures = 0;                                                          \
    for (int i = 0; i < n; ++i) {                                              \
      if (fabs(static_cast<double>(b[i][0]) - 12.0 * i) > 1e-4) ++failures;    \
      if (fabs(static_cast<double>(b[i][1]) - 12.0) > 1e-4) ++failures;        \
    }                                                                          \
    X##_REAL* c = X(alloc_real)(n);                                            \
    X(plan) f = X(plan_dft_r2c_1d)(n, c, a, FFTW_ESTIMATE);                    \
    X(plan) g = X(plan_dft_c2r_2d)(3, 4, a, c, FFTW_ESTIMATE);                 \
    X(plan) h = X(plan_dft_r2c_2d)(3, 4, c, a, FFTW_ESTIMATE);                 \
    X(plan) k = X(plan_dft_c2r_1d)(n, a, c, FFTW_ESTIMATE);                    \
    X(plan)                                                                    \
    l = X(plan_many_dft_r2c)(1, &n, 1, c, nullptr, 1, n, a, nullptr, 1, 7, 0); \
    X(plan)                                                                    \
    m = X(plan_many_dft_c2r)(1, &n, 1, a, nullptr, 1, 7, c, nullptr, 1, n, 0); \
    if (!f || !g || !h || !k || !l || !m) return 1;                            \
    for (int i = 0; i < n; ++i) c[i] = static_cast<X##_REAL>(i);               \
    X(execute)(f);                                                             \
    X(execute_dft_c2r)(k, a, c);                                               \
    X(execute)(h);                                                             \
    X(execute)(g);                                                             \
    X(execute_dft_r2c)(l, c, a);                                               \
    X(execute)(m);                                                             \
    for (int i = 0; i < n; ++i) {                                              \
      if (fabs(static_cast<double>(c[i]) - 1728.0 * i) > 1e-1) ++failures;     \
    }                                                                          \
    for (X(plan) plan : {f, g, h, k, l, m}) X(destroy_plan)(plan);             \
    X(free)(c);                                                                \
    X(destroy_plan)(p);                                                        \
    X(destroy_plan)(q);                                                        \
    X(destroy_plan)(r);                                                        \
    X(free)(a);                                                                \
    X(free)(b);                                                                \
    X(forget_wisdom)();                                                        \
    X(cleanup)();                                                              \
    return failures;                                                           \
  }
#define PASTE_DOUBLE_REAL double
#define PASTE_FLOAT_REAL float
DEFINE_TEST(TestDouble, PASTE_DOUBLE)
DEFINE_TEST(TestFloat, PASTE_FLOAT)

int main() {
  EXECUTE(nullptr);
  const int failures = TestDouble() + TestFloat();
  printf("%d failures\n", failures);
  return failures != 0;
}
