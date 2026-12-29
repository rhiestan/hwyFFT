// Roots of unity.
#ifndef HWYFFT_SRC_TRIG_H_
#define HWYFFT_SRC_TRIG_H_

#include <math.h>
#include <stdint.h>

#include <utility>

namespace hwyfft {

struct Root {
  double re, im;
};

// exp(-2 pi i k / n), correct to about one unit in the last place. The angle
// is reduced exactly, in integers, to at most 1/8 of the circle.
// Requires n < 2^61.
inline Root UnitRoot(uint64_t k, uint64_t n) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  k %= n;
  // The angle is `quadrant` quarter turns plus r / (4n) turns, 0 <= r < n.
  const uint64_t quadrant = 4 * k / n;
  uint64_t r = 4 * k - quadrant * n;
  const bool mirror = 2 * r > n;  // above 45 degrees
  if (mirror) r = n - r;
  const double angle =
      kTwoPi * (static_cast<double>(r) / (4.0 * static_cast<double>(n)));
  double c = cos(angle);
  double s = sin(angle);
  if (mirror) std::swap(c, s);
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

}  // namespace hwyfft

#endif  // HWYFFT_SRC_TRIG_H_
