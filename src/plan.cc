// Planning: factorization, tables and the order of the loops. Independent of
// the SIMD target except for the number of lanes.
#include "src/plan.h"

#include <stdint.h>
#include <stdlib.h>

#include <algorithm>
#include <map>
#include <utility>

#include "src/trig.h"

namespace hwyfft {
namespace {

// Lines up to this length are always transformed several at a time if there
// are enough of them; longer ones would not fit into the L2 cache then.
constexpr size_t kMaxLaneBytes = size_t{512} * 1024;

// Prime factors in ascending order.
std::vector<size_t> PrimeFactors(size_t n) {
  std::vector<size_t> factors;
  for (size_t p = 2; p * p <= n; p += (p == 2 ? 1 : 2)) {
    for (; n % p == 0; n /= p) factors.push_back(p);
  }
  if (n > 1) factors.push_back(n);
  return factors;
}

bool HasDirectKernels(size_t n) {
  return n == 1 || PrimeFactors(n).back() <= kMaxDirectPrime;
}

// The smallest length >= n without prime factors above 5.
size_t NextFastLength(size_t n) {
  size_t best = SIZE_MAX;
  for (size_t p5 = 1; p5 < best; p5 *= 5) {
    for (size_t p3 = p5; p3 < best; p3 *= 3) {
      size_t m = p3;
      while (m < n) m *= 2;
      best = std::min(best, m);
      if (p3 >= n) break;
    }
    if (p5 >= n) break;
  }
  return best;
}

// The largest divisor of n that is at most sqrt(n).
size_t MiddleDivisor(size_t n) {
  // The divisors are the products of the prime factors.
  std::vector<size_t> divisors = {1};
  size_t previous = 0, first_new = 0;
  for (const size_t p : PrimeFactors(n)) {
    // Repeated factors: multiply only the divisors added by the last one.
    const size_t begin = p == previous ? first_new : 0;
    const size_t end = divisors.size();
    for (size_t i = begin; i < end; ++i) divisors.push_back(divisors[i] * p);
    first_new = end;
    previous = p;
  }
  size_t best = 1;
  for (const size_t d : divisors) {
    if (d <= n / d) best = std::max(best, d);
  }
  return best;
}

template <typename T>
void StoreRoot(const Root& root, T* to) {
  to[0] = static_cast<T>(root.re);
  to[1] = static_cast<T>(root.im);
}

// Forward transform in double precision, for the tables. n must have direct
// kernels.
std::vector<Root> TransformForTables(std::vector<Root> x) {
  const size_t n = x.size();
  std::vector<Root> y(n);
  size_t s = 1;
  size_t length = n;
  for (const size_t radix : PrimeFactors(n)) {
    const size_t m = length / radix;
    std::vector<Root> w(radix);
    for (size_t p = 0; p < m; ++p) {
      for (size_t j = 0; j < radix; ++j) {
        // Input k is multiplied by exp(-2 pi i j (p + m k) / length).
        for (size_t k = 0; k < radix; ++k) {
          w[k] = UnitRoot(static_cast<uint64_t>(j) * (p + m * k), length);
        }
        for (size_t q = 0; q < s; ++q) {
          Root sum = {0.0, 0.0};
          for (size_t k = 0; k < radix; ++k) {
            const Root& a = x[q + s * (p + m * k)];
            sum.re += a.re * w[k].re - a.im * w[k].im;
            sum.im += a.re * w[k].im + a.im * w[k].re;
          }
          y[q + s * (radix * p + j)] = sum;
        }
      }
    }
    std::swap(x, y);
    s *= radix;
    length = m;
  }
  return x;
}

// The tables of Bluestein's algorithm for the length n, with a convolution
// of length m >= 2 n - 1.
template <typename T>
void MakeChirp(size_t n, size_t m, AlignedArray<T>* chirp,
               AlignedArray<T>* spectrum) {
  *chirp = AlignedArray<T>(2 * n);
  *spectrum = AlignedArray<T>(2 * m);
  std::vector<Root> filter(m, Root{0.0, 0.0});
  const double scale = 1.0 / static_cast<double>(m);
  // k^2 mod 2n, updated by (k + 1)^2 = k^2 + 2k + 1.
  uint64_t square = 0;
  for (size_t k = 0; k < n; ++k) {
    const Root c = UnitRoot(square, 2 * static_cast<uint64_t>(n));
    StoreRoot(c, chirp->data() + 2 * k);
    const Root f = {c.re * scale, -c.im * scale};
    filter[k] = f;
    if (k != 0) filter[m - k] = f;
    square = (square + 2 * static_cast<uint64_t>(k) + 1) %
             (2 * static_cast<uint64_t>(n));
  }
  filter = TransformForTables(std::move(filter));
  for (size_t k = 0; k < m; ++k) {
    StoreRoot(filter[k], spectrum->data() + 2 * k);
  }
}

template <typename T>
Stage<T> MakeStage(size_t radix, size_t m, size_t s) {
  Stage<T> stage{radix, m, s, AlignedArray<T>(2 * m * (radix - 1)), {}};
  T* to = stage.twiddles.data();
  for (size_t p = 0; p < m; ++p) {
    for (size_t j = 1; j < radix; ++j, to += 2) {
      StoreRoot(UnitRoot(static_cast<uint64_t>(p) * j, radix * m), to);
    }
  }
  if (radix % 2 != 0) {
    const size_t h = (radix - 1) / 2;
    stage.roots = AlignedArray<T>(2 * h * h);
    to = stage.roots.data();
    for (size_t k = 1; k <= h; ++k) {
      for (size_t j = 1; j <= h; ++j, to += 2) {
        const Root root = UnitRoot(j * k, radix);
        to[0] = static_cast<T>(root.re);
        to[1] = static_cast<T>(-root.im);
      }
    }
  }
  return stage;
}

// About the time of a direct transform of length n, in arbitrary units.
double DirectCost(size_t n) {
  double cost = 0.0;
  for (const size_t p : PrimeFactors(n)) {
    cost += p == 2 ? 1.0 : 0.5 + 0.6 * static_cast<double>(p);
  }
  return cost * static_cast<double>(n);
}

// Whether Rader's algorithm is the best one for n, without direct kernels.
bool UseRader(size_t n) {
  return n <= UINT32_MAX && PrimeFactors(n).size() == 1 &&
         HasDirectKernels(n - 1) &&
         DirectCost(n - 1) < DirectCost(NextFastLength(2 * n - 1));
}

// LaneFft::work_length for the length n.
size_t LaneWorkLength(size_t n) {
  return HasDirectKernels(n) || UseRader(n) ? n : NextFastLength(2 * n - 1);
}

// The smallest generator of the multiplicative group modulo the prime n.
uint64_t Generator(uint64_t n) {
  const auto power = [n](uint64_t base, uint64_t exponent) {
    uint64_t result = 1;
    for (; exponent != 0; exponent /= 2) {
      if (exponent % 2 != 0) result = result * base % n;
      base = base * base % n;
    }
    return result;
  };
  const std::vector<size_t> factors = PrimeFactors(static_cast<size_t>(n - 1));
  for (uint64_t g = 2;; ++g) {
    if (std::none_of(factors.begin(), factors.end(),
                     [&](size_t p) { return power(g, (n - 1) / p) == 1; })) {
      return g;
    }
  }
}

// The tables of Rader's algorithm for the prime n.
template <typename T>
void MakeRader(size_t n, LaneFft<T>* fft) {
  const size_t m = n - 1;
  const uint64_t g = Generator(n);
  fft->order.resize(m);
  uint64_t power = 1;
  for (size_t r = 0; r < m; ++r) {
    fft->order[r] = static_cast<uint32_t>(power);
    power = power * g % n;
  }
  std::vector<Root> filter(m);
  const double scale = 1.0 / static_cast<double>(m);
  for (size_t r = 0; r < m; ++r) {
    const Root w = UnitRoot(fft->order[r == 0 ? 0 : m - r], n);
    filter[r] = {w.re * scale, w.im * scale};
  }
  filter = TransformForTables(std::move(filter));
  fft->spectrum = AlignedArray<T>(2 * m);
  for (size_t k = 0; k < m; ++k) {
    StoreRoot(filter[k], fft->spectrum.data() + 2 * k);
  }
}

template <typename T>
std::unique_ptr<LaneFft<T>> MakeLaneFft(size_t n) {
  auto fft = std::make_unique<LaneFft<T>>();
  fft->n = n;
  fft->work_length = LaneWorkLength(n);
  if (!HasDirectKernels(n)) {
    if (UseRader(n)) {
      fft->convolution = MakeLaneFft<T>(n - 1);
      MakeRader(n, fft.get());
      return fft;
    }
    fft->convolution = MakeLaneFft<T>(fft->work_length);
    MakeChirp(n, fft->convolution->n, &fft->chirp, &fft->spectrum);
    return fft;
  }
  // Pairs of factors 2 become radix 4. (Radix 8 is slower: its many streams of
  // data compete for the same places in the cache.)
  std::vector<size_t> radices = PrimeFactors(n);
  const size_t twos =
      static_cast<size_t>(std::count(radices.begin(), radices.end(), 2));
  radices.erase(radices.begin(),
                radices.begin() + static_cast<ptrdiff_t>(twos / 2 * 2));
  radices.insert(radices.begin(), twos / 2, 4);
  size_t s = 1;
  size_t m = n;
  for (const size_t radix : radices) {
    m /= radix;
    fft->stages.push_back(MakeStage<T>(radix, m, s));
    s *= radix;
  }
  return fft;
}

// Makes the tables of a plan; equal lengths share them.
template <typename T>
class TableMaker {
 public:
  explicit TableMaker(size_t lanes) : lanes_(lanes) {}

  std::shared_ptr<const LaneFft<T>> Lane(size_t n) {
    auto& fft = lane_ffts_[n];
    if (!fft) fft = MakeLaneFft<T>(n);
    return fft;
  }

  // nullptr if a line of this length is better off in a block of lanes.
  std::shared_ptr<const SingleFft<T>> Single(size_t n) {
    if (n < 4 * lanes_) return nullptr;
    auto& fft = single_ffts_[n];
    if (!fft) fft = MakeSingle(n);
    return fft;
  }

  // Scratch for a block of lanes of length n, in units of T.
  size_t LaneWork(size_t n) const { return 2 * LaneWorkLength(n) * 2 * lanes_; }

  bool FitsLanes(size_t n) const {
    return LaneWork(n) <= kMaxLaneBytes / sizeof(T);
  }

  // Whether blocks of lanes of length n are slow for the L1 cache: they do not
  // fit, and with a large power of 2 their parts compete for the same places.
  bool LanesConflict(size_t n) const {
    return n % 256 == 0 && HasDirectKernels(n) &&
           LaneWork(n) * sizeof(T) > size_t{64} * 1024;
  }

 private:
  std::unique_ptr<SingleFft<T>> MakeSingle(size_t n) {
    auto fft = std::make_unique<SingleFft<T>>();
    fft->n = n;
    const size_t n1 = MiddleDivisor(n);
    const size_t n2 = n / n1;
    const bool direct = HasDirectKernels(n);
    // With a large prime factor, a split only helps if the lanes are used
    // well and the longer part is still small.
    if (!direct && (n1 < lanes_ || n2 > 4096)) {
      fft->convolution = MakeSingle(NextFastLength(2 * n - 1));
      fft->work_size = 2 * PaddedSize(fft->convolution->n, lanes_) +
                       fft->convolution->work_size;
      MakeChirp(n, fft->convolution->n, &fft->chirp, &fft->spectrum);
      return fft;
    }
    fft->columns = Lane(n1);
    fft->rows = Lane(n2);
    // With the odd number of extra vector pairs, equal positions in different
    // blocks do not compete for the same places in the cache.
    fft->row_stride = (fft->rows->work_length | 1) + 2;
    fft->work_size = (n1 + lanes_ - 1) / lanes_ * fft->row_stride * 2 * lanes_ +
                     std::max(LaneWork(n1), LaneWork(n2) / 2);
    const size_t blocks = (n2 + lanes_ - 1) / lanes_;
    fft->twiddles = AlignedArray<T>(blocks * n1 * 2 * lanes_);
    T* to = fft->twiddles.data();
    for (size_t block = 0; block < blocks; ++block) {
      for (size_t k = 0; k < n1; ++k, to += 2 * lanes_) {
        for (size_t lane = 0; lane < lanes_; ++lane) {
          const uint64_t j = block * lanes_ + lane;
          const Root root = UnitRoot(j * k, n);
          to[lane] = static_cast<T>(root.re);
          to[lanes_ + lane] = static_cast<T>(root.im);
        }
      }
    }
    return fft;
  }

  const size_t lanes_;
  std::map<size_t, std::shared_ptr<const LaneFft<T>>> lane_ffts_;
  std::map<size_t, std::shared_ptr<const SingleFft<T>>> single_ffts_;
};

// Takes the loop that the lanes run over out of `loops`: one that fills the
// vectors, preferably with adjacent lines.
Loop TakeLaneLoop(std::vector<Loop>* loops, size_t lanes) {
  if (loops->empty()) return Loop();
  const auto better = [lanes](const Loop& a, const Loop& b) {
    const bool a_fills = a.n >= lanes;
    const bool b_fills = b.n >= lanes;
    if (a_fills != b_fills) return a_fills;
    if (!a_fills) return a.n > b.n;
    return std::abs(a.out) < std::abs(b.out);
  };
  const auto best = std::min_element(loops->begin(), loops->end(), better);
  const Loop loop = *best;
  loops->erase(best);
  return loop;
}

}  // namespace

template <typename T>
Transform<T> MakeTransform(const std::vector<Loop>& dims,
                           const std::vector<Loop>& batches, bool backward,
                           size_t lanes) {
  Transform<T> transform;
  transform.backward = backward;
  for (const Loop& batch : batches) {
    if (batch.n == 0) return transform;
  }

  // The dimensions to transform. If there is none, one of length 1 copies
  // the data.
  std::vector<Loop> lines;
  for (const Loop& dim : dims) {
    if (dim.n > 1) lines.push_back(dim);
  }
  if (lines.empty()) lines.push_back(Loop());

  TableMaker<T> tables(lanes);
  for (size_t d = lines.size(); d-- > 0;) {
    Pass<T> pass;
    pass.line = lines[d];
    for (const Loop& batch : batches) {
      if (batch.n > 1) pass.outer.push_back(batch);
    }
    for (size_t i = 0; i < lines.size(); ++i) {
      if (i != d) pass.outer.push_back(lines[i]);
    }
    // All passes but the first work in place, in the output.
    if (d + 1 != lines.size()) {
      pass.line.in = pass.line.out;
      for (Loop& loop : pass.outer) loop.in = loop.out;
    }
    pass.lanes = TakeLaneLoop(&pass.outer, lanes);

    // Blocks of lanes if the lines fill them and fit into the cache; what
    // is left over, or everything, line by line.
    const size_t n = pass.line.n;
    pass.single_fft = tables.Single(n);
    const bool adjacent = pass.line.in == 1 && pass.line.out == 1;
    const bool blocks = pass.single_fft == nullptr ||
                        (pass.lanes.n > lanes / 2 && tables.FitsLanes(n) &&
                         !(adjacent && tables.LanesConflict(n)));
    if (pass.single_fft != nullptr) {
      pass.max_single = blocks ? lanes / 2 : lanes;
      size_t size = pass.single_fft->work_size;
      if (!tables.FitsLanes(n) && !adjacent && pass.lanes.n >= lanes &&
          (pass.line.in == 1 || pass.lanes.in == 1) &&
          (pass.line.out == 1 || pass.lanes.out == 1)) {
        // At least a cache line of 64 bytes; more is not faster.
        pass.buffer_lines = std::max(lanes, 64 / (2 * sizeof(T)));
        // Equal positions in different lines do not compete for the same
        // places in the cache.
        pass.buffer_step = PaddedSize(n, lanes) / 2 + 128 / sizeof(T);
        size +=
            2 * pass.buffer_step * std::min(pass.buffer_lines, pass.lanes.n);
      }
      transform.work_size = std::max(transform.work_size, size);
    }
    if (blocks) {
      pass.lane_fft = tables.Lane(n);
      transform.work_size = std::max(transform.work_size, tables.LaneWork(n));
    }
    transform.passes.push_back(std::move(pass));
  }
  return transform;
}

template <typename T>
RealPass<T> MakeRealPass(const Loop& line, const std::vector<Loop>& batches,
                         bool to_real, size_t lanes) {
  RealPass<T> pass;
  pass.to_real = to_real;
  pass.line = line;
  for (const Loop& batch : batches) {
    if (batch.n != 1) pass.outer.push_back(batch);
  }
  pass.lanes = TakeLaneLoop(&pass.outer, lanes);

  const size_t n = line.n;
  const size_t length = n % 2 == 0 ? n / 2 : n;
  TableMaker<T> tables(lanes);
  pass.single_fft = tables.Single(length);
  const bool blocks = pass.single_fft == nullptr ||
                      (pass.lanes.n > lanes / 2 && tables.FitsLanes(length));
  if (pass.single_fft != nullptr) {
    pass.max_single = blocks ? lanes / 2 : lanes;
    pass.work_size = PaddedSize(length, lanes) + pass.single_fft->work_size;
  }
  if (blocks) {
    pass.lane_fft = tables.Lane(length);
    // Each of the two arrays has room for a spectrum of n / 2 + 1 numbers.
    pass.work_size =
        std::max(pass.work_size, tables.LaneWork(length) + 4 * lanes);
  }
  if (n % 2 == 0) {
    const size_t count = n / 4 + 1;
    pass.twiddles = AlignedArray<T>(2 * count);
    for (size_t k = 0; k < count; ++k) {
      StoreRoot(UnitRoot(k, n), pass.twiddles.data() + 2 * k);
    }
  }
  return pass;
}

template Transform<float> MakeTransform(const std::vector<Loop>&,
                                        const std::vector<Loop>&, bool, size_t);
template Transform<double> MakeTransform(const std::vector<Loop>&,
                                         const std::vector<Loop>&, bool,
                                         size_t);
template RealPass<float> MakeRealPass(const Loop&, const std::vector<Loop>&,
                                      bool, size_t);
template RealPass<double> MakeRealPass(const Loop&, const std::vector<Loop>&,
                                       bool, size_t);

}  // namespace hwyfft
