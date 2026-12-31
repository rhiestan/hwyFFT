// Accuracy and layouts of the complex transforms.
#include <math.h>

#include <vector>

#include "doctest/doctest.h"
#include "test_util.h"

namespace {

constexpr int kSigns[] = {HWYFFT_FORWARD, HWYFFT_BACKWARD};

void CheckBothPrecisions(const Problem& p) {
  CheckProblem<double>(p);
  CheckProblem<float>(p);
}

}  // namespace

TEST_CASE("the reference uses correct roots of unity") {
  // Computed with 60 digits by an independent program.
  struct Case {
    uint64_t k, n;
    DD re, im;
  };
  const Case cases[] = {
      {1, 3, {-0.5, 1e-59}, {-0.8660254037844386, -5.0175421109034514e-17}},
      {1,
       5,
       {0.30901699437494745, -2.716057601841253e-17},
       {-0.9510565162951535, -4.0934500900087295e-17}},
      {1,
       7,
       {0.6234898018587335, 4.716099920540896e-17},
       {-0.7818314824680298, -5.074320362582868e-18}},
      {3,
       8,
       {-0.7071067811865476, 4.833646656726457e-17},
       {-0.7071067811865476, 4.833646656726457e-17}},
      {2,
       11,
       {0.41541501300188644, -9.55521234376718e-18},
       {-0.9096319953545183, -4.130147701646423e-17}},
      {17,
       101,
       {0.4909940809733222, 1.1078355730629905e-17},
       {-0.8711629080999505, 1.2629126987136567e-18}},
      {100,
       101,
       {0.9980655971335943, 1.9484289220373284e-17},
       {0.06216963743148053, -2.3000719705976295e-18}},
      {5, 12, {-0.8660254037844386, -5.0175421109034514e-17}, {-0.5, -9e-60}},
      {1,
       1000003,
       {0.9999999999802609, 8.876626586138366e-18},
       {-6.283166457638872e-06, -2.7731031586815164e-23}},
      {777777,
       1000003,
       {0.17362892697718327, 3.953661864049627e-18},
       {0.9848111472342055, 1.573980112372243e-18}},
      {499979,
       1000003,
       {-0.9999999900070855, -1.3999141011664795e-17},
       {-0.0001413712448269012, -3.94464223022919e-21}},
      {1234567,
       4194304,
       {-0.2750288858954706, -2.1471309247056257e-17},
       {-0.9614359635062005, -2.5898018807477926e-17}},
  };
  for (const Case& c : cases) {
    CAPTURE(c.k);
    CAPTURE(c.n);
    const ComplexDD root = UnitRootDD(c.k, c.n);
    CHECK(fabs((root.re - c.re).hi) < 1e-31);
    CHECK(fabs((root.im - c.im).hi) < 1e-31);
  }
}

TEST_CASE_TEMPLATE("batches of all lengths up to 512", T, float, double) {
  // 19 lines: full vectors and a rest with any number of lanes up to 16.
  for (int n = 1; n <= 512; ++n) {
    for (const int sign : kSigns) {
      Problem p;
      p.n = {n};
      p.howmany = 19;
      p.sign = sign;
      p.in_place = (n + (sign > 0)) % 2 == 0;
      CheckProblem<T>(p);
    }
  }
}

TEST_CASE_TEMPLATE("single transforms of all lengths up to 512", T, float,
                   double) {
  for (int n = 1; n <= 512; ++n) {
    for (const int sign : kSigns) {
      Problem p;
      p.n = {n};
      p.sign = sign;
      p.in_place = (n + (sign > 0)) % 2 != 0;
      CheckProblem<T>(p);
    }
  }
}

TEST_CASE("larger lengths") {
  // Powers of 2, 3 and 5 and their products, primes with n - 1 smooth or
  // not, products with a large prime, squares of primes.
  for (const int n : {1000, 1009, 1024, 1031, 1080, 1202, 1331, 2018, 2048,
                      2187, 2209, 2400, 3125, 3131, 4096, 4099}) {
    for (const int howmany : {1, 3}) {
      Problem p;
      p.n = {n};
      p.howmany = howmany;
      p.sign = n % 3 == 0 ? HWYFFT_BACKWARD : HWYFFT_FORWARD;
      p.in_place = howmany == 3;
      CheckBothPrecisions(p);
    }
  }
}

TEST_CASE("every batch size") {
  for (const int n : {1, 4, 30, 37, 101, 240}) {
    for (int howmany = 1; howmany <= 35; ++howmany) {
      for (const bool in_place : {false, true}) {
        Problem p;
        p.n = {n};
        p.howmany = howmany;
        p.in_place = in_place;
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE("strides and distances") {
  struct Case {
    Layout in, out;
  };
  for (const int n : {1, 2, 15, 64, 101, 300}) {
    const int howmany = 11;
    const Case cases[] = {
        // Lines apart, elements apart.
        {{{}, 1, n + 3}, {{}, 1, n + 1}},
        {{{}, 3, 3 * n + 2}, {{}, 2, 2 * n}},
        // Interleaved lines.
        {{{}, howmany, 1}, {{}, howmany, 1}},
        {{{}, howmany + 2, 1}, {{}, 1, n}},
        {{{}, 1, n}, {{}, howmany + 1, 1}},
        {{{}, 2 * howmany, 2}, {{}, 3 * howmany, 3}},
        // Backwards.
        {{{}, -1, n}, {{}, 1, -n}},
        {{{}, howmany, -1}, {{}, -howmany, 1}},
    };
    for (const Case& c : cases) {
      for (const bool in_place : {false, true}) {
        for (const int sign : kSigns) {
          Problem p;
          p.n = {n};
          p.howmany = howmany;
          p.in = c.in;
          p.out = c.out;
          p.in_place = in_place;
          p.sign = sign;
          CheckBothPrecisions(p);
          p.out = c.in;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE("long lines apart and interleaved") {
  // Too long for a block of lanes with any target: these are copied to a
  // buffer, in blocks of up to 16, if there are enough of them.
  struct Case {
    Layout in, out;
  };
  for (const int n : {8209, 8400}) {
    for (const int howmany : {1, 3, 4, 7, 16, 21}) {
      const Case cases[] = {
          {{{}, howmany, 1}, {{}, howmany, 1}},
          {{{}, howmany + 1, 1}, {{}, 1, n + 2}},
          {{{}, 1, n}, {{}, howmany, 1}},
          {{{}, -howmany, 1}, {{}, howmany + 3, -1}},
      };
      for (const Case& c : cases) {
        for (const bool in_place : {false, true}) {
          Problem p;
          p.n = {n};
          p.howmany = howmany;
          p.in = c.in;
          p.out = c.out;
          p.in_place = in_place;
          p.sign = howmany % 2 == 0 ? HWYFFT_FORWARD : HWYFFT_BACKWARD;
          CheckBothPrecisions(p);
        }
      }
    }
  }
}

TEST_CASE("two dimensions") {
  const std::vector<int> sizes[] = {
      {1, 1},   {1, 7},   {7, 1},   {2, 2},    {3, 5},   {5, 3},    {4, 16},
      {16, 4},  {37, 8},  {8, 37},  {31, 33},  {64, 64}, {17, 100}, {100, 17},
      {2, 257}, {257, 2}, {48, 60}, {101, 20}, {20, 101}};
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

TEST_CASE("nembed") {
  const std::vector<int> n = {6, 10};
  const Layout layouts[] = {
      {{6, 10}, 1, 60},  {{6, 13}, 1, 100},
      {{9, 12}, 2, 300}, {{-1, 11}, 5, 1},  // nembed[0] does not matter
      {{7, 10}, 4, 1},
  };
  for (const Layout& in : layouts) {
    for (const Layout& out : layouts) {
      for (const bool in_place : {false, true}) {
        Problem p;
        p.n = n;
        p.howmany = 4;
        p.in = in;
        p.out = out;
        p.in_place = in_place;
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE("three and four dimensions") {
  for (const std::vector<int>& n :
       {std::vector<int>{4, 6, 10}, {12, 1, 9}, {7, 11, 5}, {3, 4, 5, 6}}) {
    for (const int howmany : {1, 2}) {
      for (const bool in_place : {false, true}) {
        Problem p;
        p.n = n;
        p.howmany = howmany;
        p.in_place = in_place;
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE("unaligned arrays") {
  for (size_t offset = 0; offset < 18; ++offset) {
    for (const int howmany : {1, 16}) {
      for (const bool in_place : {false, true}) {
        Problem p;
        p.n = {60};
        p.howmany = howmany;
        p.in_place = in_place;
        p.offset = offset;
        CheckBothPrecisions(p);
        p.n = {12, 16};
        CheckBothPrecisions(p);
      }
    }
  }
}

TEST_CASE_TEMPLATE("very long transforms", T, float, double) {
  // Selected frequencies compared with the definition, and the round trip.
  for (const int n :
       {65536, 65537, 100000, 100003, 59049, 202 * 499, 1000000, 1048576}) {
    CAPTURE(n);
    const size_t size = static_cast<size_t>(n);
    Random random(size);
    std::vector<T> x(2 * size);
    for (T& v : x) v = static_cast<T>(random());
    std::vector<T> y(2 * size);
    auto* in = reinterpret_cast<typename Api<T>::Complex*>(x.data());
    auto* out = reinterpret_cast<typename Api<T>::Complex*>(y.data());
    const auto forward =
        Api<T>::Plan1d(n, in, out, HWYFFT_FORWARD, HWYFFT_ESTIMATE);
    const auto backward =
        Api<T>::Plan1d(n, out, out, HWYFFT_BACKWARD, HWYFFT_ESTIMATE);
    REQUIRE(forward != nullptr);
    REQUIRE(backward != nullptr);
    Api<T>::Execute(forward);

    double input_norm = 0.0;
    for (const T v : x) input_norm += static_cast<double>(v) * v;
    const size_t frequencies[5] = {0, 1, size / 3, size / 2, size - 1};
    ComplexDD expected[5];
    DirectOutputs(x.data(), size, frequencies, 5, expected);
    double error = 0.0;
    for (size_t i = 0; i < 5; ++i) {
      const size_t k = frequencies[i];
      const ComplexDD& sum = expected[i];
      const double re = (sum.re - DD{static_cast<double>(y[2 * k]), 0.0}).hi;
      const double im =
          (sum.im - DD{static_cast<double>(y[2 * k + 1]), 0.0}).hi;
      error += re * re + im * im;
    }
    // By Parseval's theorem the mean square of the output is input_norm.
    const double relative = sqrt(error / 5.0 / input_norm);
    CHECK(relative < kMaxError * ErrorUnit<T>(size));

    Api<T>::Execute(backward);
    error = 0.0;
    for (size_t i = 0; i < 2 * size; ++i) {
      const double e = static_cast<double>(y[i]) / n - x[i];
      error += e * e;
    }
    CHECK(sqrt(error / input_norm) < 2.0 * kMaxError * ErrorUnit<T>(size));
    Api<T>::Destroy(forward);
    Api<T>::Destroy(backward);
  }
}
