// Accuracy and layouts of the real transforms.
#include <math.h>

#include <vector>

#include "doctest/doctest.h"
#include "test_util.h"

namespace {

constexpr int kSigns[] = {HWYFFT_FORWARD, HWYFFT_BACKWARD};

void CheckBothPrecisions(const Problem& p) {
  CheckRealProblem<double>(p);
  CheckRealProblem<float>(p);
}

// The size of a spectrum.
int Half(int n) { return n / 2 + 1; }

}  // namespace

TEST_CASE_TEMPLATE("real: all lengths up to 512", T, float, double) {
  for (int n = 1; n <= 512; ++n) {
    for (const int sign : kSigns) {
      for (const int howmany : {1, 19}) {
        Problem p;
        p.n = {n};
        p.howmany = howmany;
        p.sign = sign;
        p.in_place = (n / 2 + (sign > 0) + howmany / 2) % 2 == 0;
        CheckRealProblem<T>(p);
      }
    }
  }
}

TEST_CASE("real: larger lengths") {
  for (const int n : {1000, 1009, 1024, 1080, 1202, 2018, 2048, 2187, 2400,
                      3125, 3131, 4096, 4099, 4100}) {
    for (const int howmany : {1, 3}) {
      for (const int sign : kSigns) {
        Problem p;
        p.n = {n};
        p.howmany = howmany;
        p.sign = sign;
        p.in_place = howmany == 3;
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE("real: every batch size") {
  for (const int n : {1, 2, 4, 30, 37, 101, 240}) {
    for (int howmany = 1; howmany <= 35; ++howmany) {
      Problem p;
      p.n = {n};
      p.howmany = howmany;
      for (const int sign : kSigns) {
        p.sign = sign;
        p.in_place = (howmany + (sign > 0)) % 2 == 0;
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE("real: strides and distances") {
  struct Case {
    Layout real, complex;
  };
  for (const int n : {1, 2, 15, 64, 101, 300}) {
    const int howmany = 11;
    const int h = Half(n);
    const Case cases[] = {
        // Lines apart, elements apart.
        {{{}, 1, n + 3}, {{}, 1, h + 1}},
        {{{}, 1, 2 * h + 2}, {{}, 1, h + 1}},
        {{{}, 3, 3 * n + 2}, {{}, 2, 2 * h}},
        {{{}, 1, n}, {{}, 1, h}},
        // Interleaved lines.
        {{{}, howmany, 1}, {{}, howmany, 1}},
        {{{}, howmany + 2, 1}, {{}, 1, h}},
        {{{}, 1, n}, {{}, howmany + 1, 1}},
        {{{}, 2 * howmany, 2}, {{}, 3 * howmany, 3}},
        // Backwards.
        {{{}, -1, n}, {{}, 1, -h}},
        {{{}, 1, -2 * h}, {{}, 1, -h}},
        {{{}, howmany, -1}, {{}, -howmany, 1}},
    };
    for (const Case& c : cases) {
      for (const bool in_place : {false, true}) {
        for (const int sign : kSigns) {
          Problem p;
          p.n = {n};
          p.howmany = howmany;
          p.in = sign == HWYFFT_FORWARD ? c.real : c.complex;
          p.out = sign == HWYFFT_FORWARD ? c.complex : c.real;
          p.in_place = in_place;
          p.sign = sign;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE("real: several dimensions") {
  const std::vector<int> sizes[] = {
      {1, 1},     {1, 7},     {7, 1},     {2, 2},       {3, 5},   {5, 3},
      {4, 16},    {16, 4},    {37, 8},    {8, 37},      {31, 33}, {64, 64},
      {17, 100},  {100, 17},  {2, 257},   {257, 2},     {48, 60}, {101, 20},
      {4, 6, 10}, {12, 1, 9}, {7, 11, 5}, {3, 4, 5, 6}, {1, 9, 1}};
  for (const std::vector<int>& n : sizes) {
    for (const int howmany : {1, 3}) {
      for (const bool in_place : {false, true}) {
        for (const int sign : kSigns) {
          Problem p;
          p.n = n;
          p.howmany = howmany;
          p.in_place = in_place;
          p.sign = sign;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE("real: nembed") {
  const Layout reals[] = {{{6, 10}, 1, 60},
                          {{6, 12}, 1, 72},
                          {{6, 12}, 1, 80},
                          {{9, 14}, 2, 300},
                          {{-1, 11}, 5, 1}};
  const Layout complexes[] = {
      {{6, 6}, 1, 36}, {{6, 6}, 1, 40}, {{9, 7}, 2, 150}, {{-1, 8}, 5, 1}};
  for (const Layout& real : reals) {
    for (const Layout& complex : complexes) {
      for (const bool in_place : {false, true}) {
        for (const int sign : kSigns) {
          Problem p;
          p.n = {6, 10};
          p.howmany = 4;
          p.in = sign == HWYFFT_FORWARD ? real : complex;
          p.out = sign == HWYFFT_FORWARD ? complex : real;
          p.in_place = in_place;
          p.sign = sign;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE("real: unaligned arrays") {
  for (size_t offset = 0; offset < 18; ++offset) {
    for (const int howmany : {1, 16}) {
      for (const int sign : kSigns) {
        Problem p;
        p.howmany = howmany;
        p.sign = sign;
        p.offset = offset;
        p.in_place = offset % 4 >= 2;
        for (const std::vector<int>& n :
             {std::vector<int>{60}, {75}, {12, 16}}) {
          p.n = n;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE_TEMPLATE("real: invalid arguments give no plan", T, float, double) {
  using A = Api<T>;
  std::vector<T> real(64);
  std::vector<T> numbers(64);
  auto* complex = reinterpret_cast<typename A::Complex*>(numbers.data());
  const int n[2] = {4, 4};
  const int small[2] = {4, 3};
  const auto r2c = [&](int rank, const int* lengths, const int* inembed,
                       int istride, const int* onembed, int ostride, int odist,
                       int howmany, unsigned flags) {
    const auto plan =
        A::PlanManyR2c(rank, lengths, howmany, real.data(), inembed, istride,
                       16, complex, onembed, ostride, odist, flags);
    const bool valid = plan != nullptr;
    A::Destroy(plan);
    return valid;
  };
  CHECK(r2c(2, n, nullptr, 1, nullptr, 1, 12, 2, 0));
  CHECK(r2c(2, n, nullptr, 1, small, 1, 12, 2, 0));  // 3 = 4 / 2 + 1
  CHECK(r2c(2, n, nullptr, 1, nullptr, 1, 12, 0, 0));
  CHECK_FALSE(r2c(0, n, nullptr, 1, nullptr, 1, 12, 2, 0));
  CHECK_FALSE(r2c(2, nullptr, nullptr, 1, nullptr, 1, 12, 2, 0));
  CHECK_FALSE(r2c(2, n, small, 1, nullptr, 1, 12, 2, 0));
  CHECK_FALSE(r2c(2, n, nullptr, 0, nullptr, 1, 12, 2, 0));
  CHECK_FALSE(r2c(2, n, nullptr, 1, nullptr, 0, 12, 2, 0));
  CHECK_FALSE(r2c(2, n, nullptr, 1, nullptr, 1, 0, 2, 0));
  CHECK_FALSE(r2c(2, n, nullptr, 1, nullptr, 1, 12, -1, 0));
  CHECK_FALSE(r2c(2, n, nullptr, 1, nullptr, 1, 12, 2, HWYFFT_WISDOM_ONLY));
  CHECK(A::Plan1dR2c(0, real.data(), complex, 0) == nullptr);
  CHECK(A::Plan1dC2r(-3, complex, real.data(), 0) == nullptr);
  A::ExecuteR2c(nullptr, real.data(), complex);
  A::ExecuteC2r(nullptr, complex, real.data());
}

TEST_CASE_TEMPLATE("real: basic interface and round trip", T, float, double) {
  using A = Api<T>;
  for (const std::vector<int>& n :
       {std::vector<int>{100000}, {65536}, {30011}, {500, 509}, {512, 640}}) {
    size_t size = 1;
    for (const int length : n) size *= static_cast<size_t>(length);
    const size_t half = size / static_cast<size_t>(n.back()) *
                        static_cast<size_t>(Half(n.back()));
    Random random(size);
    std::vector<T> x(size);
    for (T& v : x) v = static_cast<T>(random());
    std::vector<T> spectrum(2 * half);
    std::vector<T> y(size);
    auto* complex = reinterpret_cast<typename A::Complex*>(spectrum.data());
    const bool one = n.size() == 1;
    const auto r2c = one ? A::Plan1dR2c(n[0], x.data(), complex, 0)
                         : A::Plan2dR2c(n[0], n[1], x.data(), complex, 0);
    const auto c2r = one ? A::Plan1dC2r(n[0], complex, y.data(), 0)
                         : A::Plan2dC2r(n[0], n[1], complex, y.data(), 0);
    REQUIRE(r2c != nullptr);
    REQUIRE(c2r != nullptr);
    A::Execute(r2c);
    A::Execute(c2r);
    A::Destroy(r2c);
    A::Destroy(c2r);
    double error = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < size; ++i) {
      const double e =
          static_cast<double>(y[i]) / static_cast<double>(size) - x[i];
      error += e * e;
      norm += static_cast<double>(x[i]) * x[i];
    }
    CHECK(sqrt(error / norm) < 2.0 * kMaxError * ErrorUnit<T>(size));

    // The spectrum, against the complex transform.
    std::vector<T> z(2 * size);
    for (size_t i = 0; i < size; ++i) z[2 * i] = x[i];
    auto* all = reinterpret_cast<typename A::Complex*>(z.data());
    const auto plan =
        A::PlanMany(static_cast<int>(n.size()), n.data(), 1, all, nullptr, 1, 0,
                    all, nullptr, 1, 0, HWYFFT_FORWARD, 0);
    REQUIRE(plan != nullptr);
    A::Execute(plan);
    A::Destroy(plan);
    error = norm = 0.0;
    const size_t row = static_cast<size_t>(Half(n.back()));
    for (size_t i = 0; i < half; ++i) {
      const size_t j = i / row * static_cast<size_t>(n.back()) + i % row;
      for (size_t part = 0; part < 2; ++part) {
        const double v = z[2 * j + part];
        const double e = spectrum[2 * i + part] - v;
        error += e * e;
        norm += v * v;
      }
    }
    CHECK(sqrt(error / norm) < 2.0 * kMaxError * ErrorUnit<T>(size));
  }
}
