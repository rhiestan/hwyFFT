// The kernels for float: one instantiation per SIMD target.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/kernels_f32.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "src/kernels-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwyfft {
namespace HWY_NAMESPACE {

const Kernels<float>* GetKernelsF32() { return GetKernels<float>(); }

}  // namespace HWY_NAMESPACE
}  // namespace hwyfft
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
#include "src/target.h"

namespace hwyfft {

template <>
const Kernels<float>* ChooseKernels<float>() {
  const int64_t chosen = ChooseTarget(HWY_TARGETS);
#define HWYFFT_CHOOSE(TARGET, NAMESPACE) \
  if (chosen == (TARGET)) return NAMESPACE::GetKernelsF32();
  HWY_VISIT_TARGETS(HWYFFT_CHOOSE)
#undef HWYFFT_CHOOSE
  return nullptr;
}

}  // namespace hwyfft
#endif  // HWY_ONCE
