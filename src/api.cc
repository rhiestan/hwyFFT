// The C interface: checks the arguments, makes and executes plans.
#include <stdint.h>
#include <stdlib.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

#include "hwy/base.h"
#include "hwyfft/hwyfft.h"
#include "src/memory.h"
#include "src/plan.h"

namespace hwyfft {
namespace {

// Scratch up to this size is taken from the stack, which needs no lock.
constexpr size_t kMaxStackBytes = size_t{32} * 1024;
constexpr size_t kStackAlignment = 128;

// The layout of the input or output, as passed to plan_many_dft.
struct Layout {
  const int* nembed;
  int stride;
  int dist;
};

// The steps between the elements of an array along each dimension and from
// one transform to the next.
struct Steps {
  std::vector<ptrdiff_t> dims;
  ptrdiff_t batch = 0;
};

// *product = a * b; false if that does not fit.
bool Multiply(ptrdiff_t a, ptrdiff_t b, ptrdiff_t* product) {
  // Far away from the limits, so that sums of a few products and sizes in
  // bytes fit as well.
  constexpr ptrdiff_t kMax = PTRDIFF_MAX / 256;
  if (a != 0 && b != 0 && std::abs(a) > kMax / std::abs(b)) return false;
  *product = a * b;
  return true;
}

// nullopt if the layout is invalid: elements in the same place (other than
// an input that is the same for the whole batch) or an array too large to
// address.
std::optional<Steps> DecodeLayout(const std::vector<int>& n, int howmany,
                                  const Layout& layout, bool is_output) {
  Steps steps;
  steps.dims.resize(n.size());
  ptrdiff_t step = layout.stride;
  ptrdiff_t elements = 1;  // within one transform, in the dimensions so far
  for (size_t d = n.size(); d-- > 0;) {
    if (n[d] > 1 && step == 0) return std::nullopt;
    steps.dims[d] = n[d] > 1 ? step : 0;
    ptrdiff_t extent;
    if (!Multiply(step, n[d], &extent)) return std::nullopt;
    if (!Multiply(elements, n[d], &elements)) return std::nullopt;
    if (d == 0) break;
    const int embed = layout.nembed != nullptr ? layout.nembed[d] : n[d];
    if (embed < 1) return std::nullopt;
    const bool repeated =
        std::any_of(n.begin(), n.begin() + static_cast<ptrdiff_t>(d),
                    [](int length) { return length > 1; });
    if (repeated && embed < n[d]) return std::nullopt;
    if (!Multiply(step, embed, &step)) return std::nullopt;
  }
  if (howmany > 1) {
    if (is_output && layout.dist == 0) return std::nullopt;
    steps.batch = layout.dist;
    if (!Multiply(steps.batch, howmany, &step)) return std::nullopt;
  }
  if (!Multiply(elements, howmany, &elements)) return std::nullopt;
  return steps;
}

std::vector<Loop> MakeLoops(const std::vector<int>& n, const Steps& in,
                            const Steps& out) {
  std::vector<Loop> loops;
  for (size_t d = 0; d < n.size(); ++d) {
    loops.push_back({static_cast<size_t>(n[d]), in.dims[d], out.dims[d]});
  }
  return loops;
}

// Copies the complex numbers that the loops from number `level` on visit.
template <typename T>
void Copy(const std::vector<Loop>& loops, size_t level, const T* in, T* out) {
  if (level == loops.size()) {
    out[0] = in[0];
    out[1] = in[1];
    return;
  }
  for (size_t i = 0; i < loops[level].n; ++i) {
    const ptrdiff_t offset = 2 * static_cast<ptrdiff_t>(i);
    Copy(loops, level + 1, in + offset * loops[level].in,
         out + offset * loops[level].out);
  }
}

// A plan. T is float or double; complex numbers are pairs of T.
template <typename T>
class Plan {
 public:
  // nullptr if the arguments are not valid. Throws std::bad_alloc.
  static std::unique_ptr<Plan> Make(int rank, const int* lengths, int howmany,
                                    T* in, const Layout& in_layout, T* out,
                                    const Layout& out_layout, int sign,
                                    unsigned flags) {
    if (rank < 1 || lengths == nullptr || howmany < 0) return nullptr;
    if (sign != HWYFFT_FORWARD && sign != HWYFFT_BACKWARD) return nullptr;
    if ((flags & HWYFFT_WISDOM_ONLY) != 0) return nullptr;
    const std::vector<int> n(lengths, lengths + rank);
    if (*std::min_element(n.begin(), n.end()) < 1) return nullptr;
    const std::optional<Steps> in_steps =
        DecodeLayout(n, howmany, in_layout, false);
    const std::optional<Steps> out_steps =
        DecodeLayout(n, howmany, out_layout, true);
    if (!in_steps || !out_steps) return nullptr;
    const Kernels<T>* kernels = ChooseKernels<T>();
    if (kernels == nullptr) return nullptr;
    return std::unique_ptr<Plan>(new Plan(n, howmany, in, *in_steps, out,
                                          *out_steps, sign == HWYFFT_BACKWARD,
                                          kernels));
  }

  void Execute() const noexcept { Execute(in_, out_); }

  void Execute(const T* in, T* out) const noexcept {
    if (work_bytes_ <= kMaxStackBytes) {
      ExecuteOnStack(in, out);
    } else {
      void* work = scratch_->Acquire();
      ExecuteWith(in, out, static_cast<T*>(work));
      scratch_->Release(work);
    }
  }

 private:
  Plan(const std::vector<int>& n, int howmany, T* in, const Steps& in_steps,
       T* out, const Steps& out_steps, bool backward, const Kernels<T>* kernels)
      : kernels_(kernels), in_(in), out_(out) {
    const size_t count = static_cast<size_t>(howmany);
    const bool same_layout =
        in_steps.dims == out_steps.dims && in_steps.batch == out_steps.batch;
    if (in != out || same_layout || count == 0) {
      transform_ =
          MakeTransform<T>(MakeLoops(n, in_steps, out_steps),
                           Loop{count, in_steps.batch, out_steps.batch},
                           backward, kernels->lanes);
      work_bytes_ = transform_.work_size * sizeof(T);
    } else {
      // In place with different layouts: the result goes to a compact array
      // first, and is then copied.
      Steps compact;
      compact.dims.resize(n.size());
      size_t size = 1;
      for (size_t d = n.size(); d-- > 0;) {
        compact.dims[d] = static_cast<ptrdiff_t>(size);
        size *= static_cast<size_t>(n[d]);
      }
      compact.batch = static_cast<ptrdiff_t>(size);
      transform_ = MakeTransform<T>(MakeLoops(n, in_steps, compact),
                                    Loop{count, in_steps.batch, compact.batch},
                                    backward, kernels->lanes);
      copy_ = MakeLoops(n, compact, out_steps);
      copy_.insert(copy_.begin(), Loop{count, compact.batch, out_steps.batch});
      work_bytes_ = (transform_.work_size + 2 * size * count) * sizeof(T);
    }
    if (work_bytes_ > kMaxStackBytes) scratch_.emplace(work_bytes_);
  }

  HWY_NOINLINE void ExecuteOnStack(const T* in, T* out) const noexcept {
    alignas(kStackAlignment) unsigned char work[kMaxStackBytes];
    ExecuteWith(in, out, reinterpret_cast<T*>(work));
  }

  void ExecuteWith(const T* in, T* out, T* work) const noexcept {
    if (copy_.empty()) {
      kernels_->execute(transform_, in, out, work);
      return;
    }
    T* compact = work + transform_.work_size;
    kernels_->execute(transform_, in, compact, work);
    Copy(copy_, 0, compact, out);
  }

  const Kernels<T>* kernels_;
  T* in_;
  T* out_;
  Transform<T> transform_;
  std::vector<Loop> copy_;  // empty if the transform writes to the output
  size_t work_bytes_ = 0;
  // Used by const functions: it does its own locking.
  mutable std::optional<ScratchPool> scratch_;
};

// Plans as the C interface sees them, or nullptr.
template <typename Handle, typename T>
Handle MakePlan(int rank, const int* n, int howmany, T* in,
                const Layout& in_layout, T* out, const Layout& out_layout,
                int sign, unsigned flags) noexcept {
  try {
    return reinterpret_cast<Handle>(Plan<T>::Make(rank, n, howmany, in,
                                                  in_layout, out, out_layout,
                                                  sign, flags)
                                        .release());
  } catch (...) {
    return nullptr;
  }
}

template <typename T, typename Handle>
Plan<T>* FromHandle(Handle plan) {
  return reinterpret_cast<Plan<T>*>(plan);
}

}  // namespace
}  // namespace hwyfft

// The functions for one precision; X is the prefix, R the real type. A
// complex number is an array R[2] here.
#define HWYFFT_DEFINE_API(X, R)                                                \
  extern "C" X##_plan X##_plan_many_dft(                                       \
      int rank, const int* n, int howmany, X##_complex* in,                    \
      const int* inembed, int istride, int idist, X##_complex* out,            \
      const int* onembed, int ostride, int odist, int sign, unsigned flags) {  \
    return hwyfft::MakePlan<X##_plan>(                                         \
        rank, n, howmany, reinterpret_cast<R*>(in),                            \
        hwyfft::Layout{inembed, istride, idist}, reinterpret_cast<R*>(out),    \
        hwyfft::Layout{onembed, ostride, odist}, sign, flags);                 \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_1d(                                         \
      int n, X##_complex* in, X##_complex* out, int sign, unsigned flags) {    \
    return X##_plan_many_dft(1, &n, 1, in, nullptr, 1, 0, out, nullptr, 1, 0,  \
                             sign, flags);                                     \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_2d(int n0, int n1, X##_complex* in,         \
                                      X##_complex* out, int sign,              \
                                      unsigned flags) {                        \
    const int n[2] = {n0, n1};                                                 \
    return X##_plan_many_dft(2, n, 1, in, nullptr, 1, 0, out, nullptr, 1, 0,   \
                             sign, flags);                                     \
  }                                                                            \
                                                                               \
  /* Real transforms are not supported yet. */                                 \
  extern "C" X##_plan X##_plan_many_dft_r2c(                                   \
      int, const int*, int, R*, const int*, int, int, X##_complex*,            \
      const int*, int, int, unsigned) {                                        \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_r2c_1d(int, R*, X##_complex*, unsigned) {   \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_r2c_2d(int, int, R*, X##_complex*,          \
                                          unsigned) {                          \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" X##_plan X##_plan_many_dft_c2r(                                   \
      int, const int*, int, X##_complex*, const int*, int, int, R*,            \
      const int*, int, int, unsigned) {                                        \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_c2r_1d(int, X##_complex*, R*, unsigned) {   \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_c2r_2d(int, int, X##_complex*, R*,          \
                                          unsigned) {                          \
    return nullptr;                                                            \
  }                                                                            \
  extern "C" void X##_execute_dft_r2c(const X##_plan, R*, X##_complex*) {}     \
  extern "C" void X##_execute_dft_c2r(const X##_plan, X##_complex*, R*) {}     \
                                                                               \
  extern "C" void X##_execute(const X##_plan plan) {                           \
    if (plan != nullptr) hwyfft::FromHandle<R>(plan)->Execute();               \
  }                                                                            \
  extern "C" void X##_execute_dft(const X##_plan plan, X##_complex* in,        \
                                  X##_complex* out) {                          \
    if (plan == nullptr) return;                                               \
    hwyfft::FromHandle<R>(plan)->Execute(reinterpret_cast<R*>(in),             \
                                         reinterpret_cast<R*>(out));           \
  }                                                                            \
  extern "C" void X##_destroy_plan(X##_plan plan) {                            \
    delete hwyfft::FromHandle<R>(plan);                                        \
  }                                                                            \
                                                                               \
  extern "C" void* X##_malloc(size_t n) { return hwyfft::AllocateBytes(n); }   \
  extern "C" R* X##_alloc_real(size_t n) {                                     \
    return static_cast<R*>(hwyfft::AllocateItems(n, sizeof(R)));               \
  }                                                                            \
  extern "C" X##_complex* X##_alloc_complex(size_t n) {                        \
    return static_cast<X##_complex*>(hwyfft::AllocateItems(n, 2 * sizeof(R))); \
  }                                                                            \
  extern "C" void X##_free(void* p) { hwyfft::FreeBytes(p); }

HWYFFT_DEFINE_API(hwyfft, double)
HWYFFT_DEFINE_API(hwyfftf, float)
