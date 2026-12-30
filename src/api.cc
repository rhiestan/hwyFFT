// The C interface: checks the arguments, makes and executes plans.
#include <limits.h>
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

// The steps of a compact, row-major array.
Steps CompactSteps(const std::vector<int>& n) {
  Steps steps;
  steps.dims.resize(n.size());
  steps.batch = 1;
  for (size_t d = n.size(); d-- > 0;) {
    steps.dims[d] = steps.batch;
    steps.batch *= n[d];
  }
  return steps;
}

// Copies the elements, `width` numbers each, that the loops from number
// `level` on visit.
template <typename T>
void Copy(const std::vector<Loop>& loops, size_t level, size_t width,
          const T* in, T* out) {
  if (level == loops.size()) {
    for (size_t i = 0; i < width; ++i) out[i] = in[i];
    return;
  }
  for (size_t i = 0; i < loops[level].n; ++i) {
    const ptrdiff_t offset = static_cast<ptrdiff_t>(width * i);
    Copy(loops, level + 1, width, in + offset * loops[level].in,
         out + offset * loops[level].out);
  }
}

enum class Kind { kComplex, kRealToComplex, kComplexToReal };

// A plan. T is float or double; complex numbers are pairs of T.
template <typename T>
class Plan {
 public:
  // nullptr if the arguments are not valid. Throws std::bad_alloc. `sign` is
  // not used for real transforms.
  static std::unique_ptr<Plan> Make(Kind kind, int rank, const int* lengths,
                                    int howmany, T* in, const Layout& in_layout,
                                    T* out, const Layout& out_layout, int sign,
                                    unsigned flags) {
    if (rank < 1 || lengths == nullptr || howmany < 0) return nullptr;
    if (sign != HWYFFT_FORWARD && sign != HWYFFT_BACKWARD) return nullptr;
    if ((flags & HWYFFT_WISDOM_ONLY) != 0) return nullptr;
    const std::vector<int> n(lengths, lengths + rank);
    if (*std::min_element(n.begin(), n.end()) < 1) return nullptr;

    // The lengths of the arrays, and what nembed NULL means.
    std::vector<int> in_n = n;
    std::vector<int> out_n = n;
    std::vector<int> padded = n;
    Layout in_full = in_layout;
    Layout out_full = out_layout;
    if (kind != Kind::kComplex) {
      const int half = n.back() / 2 + 1;
      (kind == Kind::kRealToComplex ? out_n : in_n).back() = half;
      if (in == out) {
        // In place, the real lines are padded to the size of the complex ones.
        if (half > INT_MAX / 2) return nullptr;
        padded.back() = 2 * half;
        Layout& real = kind == Kind::kRealToComplex ? in_full : out_full;
        if (real.nembed == nullptr) real.nembed = padded.data();
      }
    }
    const std::optional<Steps> in_steps =
        DecodeLayout(in_n, howmany, in_full, false);
    const std::optional<Steps> out_steps =
        DecodeLayout(out_n, howmany, out_full, true);
    if (!in_steps || !out_steps) return nullptr;
    const Kernels<T>* kernels = ChooseKernels<T>();
    if (kernels == nullptr) return nullptr;
    std::unique_ptr<Plan> plan(new Plan(kernels, in, out));
    const size_t count = static_cast<size_t>(howmany);
    if (kind == Kind::kComplex) {
      plan->MakeComplex(n, count, *in_steps, *out_steps,
                        sign == HWYFFT_BACKWARD);
    } else {
      plan->MakeReal(kind == Kind::kComplexToReal, n, in_n, out_n, count,
                     *in_steps, *out_steps);
    }
    if (plan->work_bytes_ > kMaxStackBytes) {
      plan->scratch_.emplace(plan->work_bytes_);
    }
    return plan;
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
  Plan(const Kernels<T>* kernels, T* in, T* out)
      : kernels_(kernels), in_(in), out_(out) {}

  // Decides where the transforms write to: in place with layouts that do not
  // match, the result goes to a compact array first, and is then copied.
  // Returns the steps there; `size` is that of the compact array, or 0.
  Steps ChooseTarget(bool direct, const std::vector<int>& n, size_t count,
                     size_t width, const Steps& out_steps, size_t* size) {
    *size = 0;
    if (direct || count == 0) return out_steps;
    const Steps compact = CompactSteps(n);
    copy_ = MakeLoops(n, compact, out_steps);
    copy_.insert(copy_.begin(), Loop{count, compact.batch, out_steps.batch});
    copy_width_ = width;
    *size = static_cast<size_t>(compact.batch) * count * width;
    return compact;
  }

  void MakeComplex(const std::vector<int>& n, size_t count,
                   const Steps& in_steps, const Steps& out_steps,
                   bool backward) {
    const bool same_layout =
        in_steps.dims == out_steps.dims && in_steps.batch == out_steps.batch;
    size_t compact_size;
    const Steps target = ChooseTarget(in_ != out_ || same_layout, n, count, 2,
                                      out_steps, &compact_size);
    transform_ = MakeTransform<T>(MakeLoops(n, in_steps, target),
                                  {Loop{count, in_steps.batch, target.batch}},
                                  backward, kernels_->lanes);
    compact_offset_ = transform_.work_size;
    work_bytes_ = (compact_offset_ + compact_size) * sizeof(T);
  }

  void MakeReal(bool to_real, const std::vector<int>& n,
                const std::vector<int>& in_n, const std::vector<int>& out_n,
                size_t count, const Steps& in_steps, const Steps& out_steps) {
    const Steps& real = to_real ? out_steps : in_steps;
    const Steps& complex = to_real ? in_steps : out_steps;
    const size_t last = n.size() - 1;
    // In place, every line must have the same memory before and after.
    bool match =
        (n[last] == 1 || (real.dims[last] == 1 && complex.dims[last] == 1)) &&
        real.batch == 2 * complex.batch;
    bool one_dimension = true;
    for (size_t d = 0; d < last; ++d) {
      match = match && real.dims[d] == 2 * complex.dims[d];
      one_dimension = one_dimension && n[d] == 1;
    }
    size_t compact_size;
    const Steps target =
        ChooseTarget(in_ != out_ || match, out_n, count, to_real ? 1 : 2,
                     out_steps, &compact_size);

    // The steps of a RealPass are in units of T.
    const ptrdiff_t in_width = to_real ? 2 : 1;
    const ptrdiff_t out_width = to_real ? 1 : 2;
    batch_ = {count, in_width * in_steps.batch, out_width * target.batch};
    Steps real_in = in_steps;
    std::vector<Loop> batches;
    if (to_real && !one_dimension) {
      // Transform by transform: the complex passes write to an array in the
      // scratch, from which the RealPass reads.
      real_in = CompactSteps(in_n);
      std::vector<Loop> dims = MakeLoops(in_n, in_steps, real_in);
      const Loop line = dims.back();
      dims.pop_back();
      transform_ = MakeTransform<T>(dims, {line}, true, kernels_->lanes);
      spectrum_size_ = static_cast<size_t>(real_in.batch) * 2;
      // Rounded up so that what follows is aligned.
      spectrum_size_ = PaddedSize(spectrum_size_ / 2, kernels_->lanes);
    } else {
      batches.push_back(batch_);
      batch_ = {count == 0 ? size_t{0} : size_t{1}, 0, 0};
      if (!to_real && !one_dimension) {
        std::vector<Loop> dims = MakeLoops(out_n, target, target);
        const Loop line = dims.back();
        dims.pop_back();
        transform_ = MakeTransform<T>(
            dims, {Loop{count, target.batch, target.batch}, line}, false,
            kernels_->lanes);
      }
    }
    for (size_t d = 0; d < last; ++d) {
      batches.push_back({static_cast<size_t>(n[d]), in_width * real_in.dims[d],
                         out_width * target.dims[d]});
    }
    real_.emplace(MakeRealPass<T>(
        Loop{static_cast<size_t>(n[last]), in_width * real_in.dims[last],
             out_width * target.dims[last]},
        batches, to_real, kernels_->lanes));
    compact_offset_ =
        spectrum_size_ + std::max(transform_.work_size, real_->work_size);
    work_bytes_ = (compact_offset_ + compact_size) * sizeof(T);
  }

  HWY_NOINLINE void ExecuteOnStack(const T* in, T* out) const noexcept {
    alignas(kStackAlignment) unsigned char work[kMaxStackBytes];
    ExecuteWith(in, out, reinterpret_cast<T*>(work));
  }

  void ExecuteWith(const T* in, T* out, T* work) const noexcept {
    T* target = copy_.empty() ? out : work + compact_offset_;
    if (real_) {
      ExecuteReal(in, target, work);
    } else {
      kernels_->execute(transform_, in, target, work);
    }
    if (!copy_.empty()) Copy(copy_, 0, copy_width_, target, out);
  }

  void ExecuteReal(const T* in, T* out, T* work) const noexcept {
    if (spectrum_size_ == 0) {
      if (batch_.n == 0) return;
      kernels_->execute_real(*real_, in, out, work);
      kernels_->execute(transform_, out, out, work);
      return;
    }
    T* spectrum = work;
    work += spectrum_size_;
    for (size_t i = 0; i < batch_.n; ++i) {
      const ptrdiff_t k = static_cast<ptrdiff_t>(i);
      kernels_->execute(transform_, in + k * batch_.in, spectrum, work);
      kernels_->execute_real(*real_, spectrum, out + k * batch_.out, work);
    }
  }

  const Kernels<T>* kernels_;
  T* in_;
  T* out_;
  // Of a real transform, only the dimensions but the last one; without passes
  // if there are no others.
  Transform<T> transform_;
  std::optional<RealPass<T>> real_;
  Loop batch_;                // of a real transform, in units of T
  size_t spectrum_size_ = 0;  // c2r of several dimensions, in units of T
  std::vector<Loop> copy_;    // empty if the transform writes to the output
  size_t copy_width_ = 0;
  size_t compact_offset_ = 0;  // in the scratch, in units of T
  size_t work_bytes_ = 0;
  // Used by const functions: it does its own locking.
  mutable std::optional<ScratchPool> scratch_;
};

// Plans as the C interface sees them, or nullptr.
template <typename Handle, typename T>
Handle MakePlan(Kind kind, int rank, const int* n, int howmany, T* in,
                const Layout& in_layout, T* out, const Layout& out_layout,
                int sign, unsigned flags) noexcept {
  try {
    return reinterpret_cast<Handle>(Plan<T>::Make(kind, rank, n, howmany, in,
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
        hwyfft::Kind::kComplex, rank, n, howmany, reinterpret_cast<R*>(in),    \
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
  extern "C" X##_plan X##_plan_many_dft_r2c(                                   \
      int rank, const int* n, int howmany, R* in, const int* inembed,          \
      int istride, int idist, X##_complex* out, const int* onembed,            \
      int ostride, int odist, unsigned flags) {                                \
    return hwyfft::MakePlan<X##_plan>(                                         \
        hwyfft::Kind::kRealToComplex, rank, n, howmany, in,                    \
        hwyfft::Layout{inembed, istride, idist}, reinterpret_cast<R*>(out),    \
        hwyfft::Layout{onembed, ostride, odist}, HWYFFT_FORWARD, flags);       \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_r2c_1d(int n, R* in, X##_complex* out,      \
                                          unsigned flags) {                    \
    return X##_plan_many_dft_r2c(1, &n, 1, in, nullptr, 1, 0, out, nullptr, 1, \
                                 0, flags);                                    \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_r2c_2d(int n0, int n1, R* in,               \
                                          X##_complex* out, unsigned flags) {  \
    const int n[2] = {n0, n1};                                                 \
    return X##_plan_many_dft_r2c(2, n, 1, in, nullptr, 1, 0, out, nullptr, 1,  \
                                 0, flags);                                    \
  }                                                                            \
  extern "C" X##_plan X##_plan_many_dft_c2r(                                   \
      int rank, const int* n, int howmany, X##_complex* in,                    \
      const int* inembed, int istride, int idist, R* out, const int* onembed,  \
      int ostride, int odist, unsigned flags) {                                \
    return hwyfft::MakePlan<X##_plan>(                                         \
        hwyfft::Kind::kComplexToReal, rank, n, howmany,                        \
        reinterpret_cast<R*>(in), hwyfft::Layout{inembed, istride, idist},     \
        out, hwyfft::Layout{onembed, ostride, odist}, HWYFFT_BACKWARD, flags); \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_c2r_1d(int n, X##_complex* in, R* out,      \
                                          unsigned flags) {                    \
    return X##_plan_many_dft_c2r(1, &n, 1, in, nullptr, 1, 0, out, nullptr, 1, \
                                 0, flags);                                    \
  }                                                                            \
  extern "C" X##_plan X##_plan_dft_c2r_2d(int n0, int n1, X##_complex* in,     \
                                          R* out, unsigned flags) {            \
    const int n[2] = {n0, n1};                                                 \
    return X##_plan_many_dft_c2r(2, n, 1, in, nullptr, 1, 0, out, nullptr, 1,  \
                                 0, flags);                                    \
  }                                                                            \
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
  extern "C" void X##_execute_dft_r2c(const X##_plan plan, R* in,              \
                                      X##_complex* out) {                      \
    if (plan == nullptr) return;                                               \
    hwyfft::FromHandle<R>(plan)->Execute(in, reinterpret_cast<R*>(out));       \
  }                                                                            \
  extern "C" void X##_execute_dft_c2r(const X##_plan plan, X##_complex* in,    \
                                      R* out) {                                \
    if (plan == nullptr) return;                                               \
    hwyfft::FromHandle<R>(plan)->Execute(reinterpret_cast<R*>(in), out);       \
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
