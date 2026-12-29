// Arithmetic with about 106 bits of precision: a number is the unevaluated sum
// of two doubles. For the reference transform of the tests; `long double` is
// no more precise than double with some compilers.
//
// The error-free transformations are those of Dekker and Knuth. They need
// strict IEEE arithmetic: no contraction, no -ffast-math.
#ifndef HWYFFT_TESTS_DOUBLE_DOUBLE_H_
#define HWYFFT_TESTS_DOUBLE_DOUBLE_H_

#include <stdint.h>

struct DD {
  double hi = 0.0;
  double lo = 0.0;
};

inline DD QuickTwoSum(double a, double b) {  // |a| >= |b|
  const double s = a + b;
  return {s, b - (s - a)};
}

inline DD TwoSum(double a, double b) {
  const double s = a + b;
  const double t = s - a;
  return {s, (a - (s - t)) + (b - t)};
}

inline DD TwoProduct(double a, double b) {
  constexpr double kSplit = 134217729.0;  // 2^27 + 1
  const double p = a * b;
  const double ta = kSplit * a;
  const double tb = kSplit * b;
  const double a1 = ta - (ta - a);
  const double b1 = tb - (tb - b);
  const double a2 = a - a1;
  const double b2 = b - b1;
  return {p, ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2};
}

inline DD operator+(DD a, DD b) {
  const DD s = TwoSum(a.hi, b.hi);
  const DD t = TwoSum(a.lo, b.lo);
  const DD u = QuickTwoSum(s.hi, s.lo + t.hi);
  return QuickTwoSum(u.hi, u.lo + t.lo);
}

inline DD operator-(DD a) { return {-a.hi, -a.lo}; }
inline DD operator-(DD a, DD b) { return a + -b; }

inline DD operator*(DD a, DD b) {
  const DD p = TwoProduct(a.hi, b.hi);
  return QuickTwoSum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

// a / b for integers below 2^53.
inline DD Ratio(uint64_t a, uint64_t b) {
  const double x = static_cast<double>(a);
  const double y = static_cast<double>(b);
  const double q = x / y;
  const DD p = TwoProduct(q, y);
  return QuickTwoSum(q, ((x - p.hi) - p.lo) / y);
}

struct ComplexDD {
  DD re, im;
};

// exp(-2 pi i k / n)
inline ComplexDD UnitRootDD(uint64_t k, uint64_t n) {
  // Reduced to a quarter turn times `quadrant` and an angle of at most pi / 4.
  k %= n;
  uint64_t quadrant = 4 * k / n;
  uint64_t r = 4 * k - quadrant * n;  // the angle is r / n * (pi / 2)
  const bool mirror = 2 * r > n;
  if (mirror) r = n - r;
  const DD half_pi = {1.5707963267948966, 6.123233995736766e-17};
  const DD x = Ratio(r, n) * half_pi;
  const DD xx = -(x * x);
  // Taylor series, by Horner's scheme: 1 - x^2/(1*2) (1 - x^2/(3*4) (...)).
  DD c = {1.0, 0.0};
  DD s = {1.0, 0.0};
  for (uint64_t i = 28; i > 0; i -= 2) {
    c = DD{1.0, 0.0} + xx * c * Ratio(1, (i - 1) * i);
    s = DD{1.0, 0.0} + xx * s * Ratio(1, i * (i + 1));
  }
  s = s * x;
  if (mirror) {
    const DD t = c;
    c = s;
    s = t;
  }
  switch (quadrant) {
    case 0:
      return {c, -s};
    case 1:
      return {-s, -c};
    case 2:
      return {-c, s};
    default:
      return {s, c};
  }
}

#endif  // HWYFFT_TESTS_DOUBLE_DOUBLE_H_
