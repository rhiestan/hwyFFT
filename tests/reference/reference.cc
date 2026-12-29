#include "reference.h"

#include <map>
#include <memory>

// No std::vector: see CMakeLists.txt.

namespace {

using Array = std::unique_ptr<ComplexDD[]>;

Array Roots(size_t n) {
  Array roots(new ComplexDD[n]);
  for (size_t k = 0; k < n; ++k) roots[k] = UnitRootDD(k, n);
  return roots;
}

ComplexDD MulAdd(const ComplexDD& sum, const ComplexDD& a, const ComplexDD& b) {
  return {sum.re + (a.re * b.re - a.im * b.im),
          sum.im + (a.re * b.im + a.im * b.re)};
}

}  // namespace

void DirectDft(ComplexDD* x, size_t n, size_t step) {
  static std::map<size_t, Array> all_roots;
  Array& stored = all_roots[n];
  if (!stored) stored = Roots(n);
  const ComplexDD* roots = stored.get();
  const Array copy(new ComplexDD[n]);
  ComplexDD* y = copy.get();
  for (size_t j = 0; j < n; ++j) y[j] = x[j * step];
  for (size_t k = 0; k < n; ++k) {
    ComplexDD sum;
    size_t index = 0;  // j k mod n
    for (size_t j = 0; j < n; ++j) {
      sum = MulAdd(sum, y[j], roots[index]);
      index += k;
      if (index >= n) index -= n;
    }
    x[k * step] = sum;
  }
}

template <typename T>
void DirectOutputs(const T* x, size_t n, const size_t* frequencies,
                   size_t count, ComplexDD* outputs) {
  const Array stored = Roots(n);
  const ComplexDD* roots = stored.get();
  for (size_t i = 0; i < count; ++i) {
    ComplexDD sum;
    size_t index = 0;
    for (size_t j = 0; j < n; ++j) {
      const ComplexDD a = {{static_cast<double>(x[2 * j]), 0.0},
                           {static_cast<double>(x[2 * j + 1]), 0.0}};
      sum = MulAdd(sum, a, roots[index]);
      index += frequencies[i];
      if (index >= n) index -= n;
    }
    outputs[i] = sum;
  }
}
template void DirectOutputs(const float*, size_t, const size_t*, size_t,
                            ComplexDD*);
template void DirectOutputs(const double*, size_t, const size_t*, size_t,
                            ComplexDD*);
