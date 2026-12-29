// The interface: arguments, flags, memory and threads.
#include <limits.h>
#include <stdint.h>

#include <atomic>
#include <thread>
#include <vector>

#include "doctest/doctest.h"
#include "test_util.h"

TEST_CASE_TEMPLATE("invalid arguments give no plan", T, float, double) {
  using A = Api<T>;
  std::vector<T> memory(2000);
  auto* x = reinterpret_cast<typename A::Complex*>(memory.data());
  auto* y = x + 500;
  const int n[3] = {8, 4, 2};
  const int zero[2] = {8, 0};
  const int negative[2] = {-8, 4};
  const int embed_small[2] = {8, 3};
  const int embed_zero[2] = {8, 0};
  const int huge[3] = {INT_MAX, INT_MAX, INT_MAX};
  constexpr int F = HWYFFT_FORWARD;
  constexpr unsigned E = HWYFFT_ESTIMATE;

  const auto rejected = [](typename A::Plan plan) {
    const bool is_null = plan == nullptr;
    A::Destroy(plan);
    return is_null;
  };
  CHECK_FALSE(rejected(
      A::PlanMany(2, n, 2, x, nullptr, 1, 32, y, nullptr, 1, 32, F, E)));

  // Rank and lengths
  CHECK(
      rejected(A::PlanMany(0, n, 1, x, nullptr, 1, 1, y, nullptr, 1, 1, F, E)));
  CHECK(rejected(
      A::PlanMany(-1, n, 1, x, nullptr, 1, 1, y, nullptr, 1, 1, F, E)));
  CHECK(rejected(
      A::PlanMany(1, nullptr, 1, x, nullptr, 1, 1, y, nullptr, 1, 1, F, E)));
  CHECK(rejected(
      A::PlanMany(2, zero, 1, x, nullptr, 1, 1, y, nullptr, 1, 1, F, E)));
  CHECK(rejected(
      A::PlanMany(2, negative, 1, x, nullptr, 1, 1, y, nullptr, 1, 1, F, E)));
  CHECK(rejected(A::Plan1d(0, x, y, F, E)));
  CHECK(rejected(A::Plan1d(-5, x, y, F, E)));
  CHECK(rejected(A::Plan2d(4, 0, x, y, F, E)));
  CHECK(rejected(A::Plan2d(-1, 4, x, y, F, E)));
  // Sign
  CHECK(rejected(A::Plan1d(8, x, y, 0, E)));
  CHECK(rejected(A::Plan1d(8, x, y, 2, E)));
  // Batches and layouts
  CHECK(rejected(
      A::PlanMany(1, n, -1, x, nullptr, 1, 8, y, nullptr, 1, 8, F, E)));
  CHECK(
      rejected(A::PlanMany(1, n, 2, x, nullptr, 0, 8, y, nullptr, 1, 8, F, E)));
  CHECK(
      rejected(A::PlanMany(1, n, 2, x, nullptr, 1, 8, y, nullptr, 0, 8, F, E)));
  CHECK(
      rejected(A::PlanMany(1, n, 2, x, nullptr, 1, 8, y, nullptr, 1, 0, F, E)));
  CHECK(rejected(
      A::PlanMany(2, n, 1, x, embed_small, 1, 0, y, nullptr, 1, 0, F, E)));
  CHECK(rejected(
      A::PlanMany(2, n, 1, x, nullptr, 1, 0, y, embed_zero, 1, 0, F, E)));
  // More elements than there are addresses
  CHECK(rejected(
      A::PlanMany(3, huge, 1, x, nullptr, 1, 0, y, nullptr, 1, 0, F, E)));
  // There is no wisdom.
  CHECK(rejected(A::Plan1d(8, x, y, F, HWYFFT_WISDOM_ONLY)));
}

TEST_CASE_TEMPLATE("real transforms are not supported yet", T, float, double) {
  using A = Api<T>;
  std::vector<T> real(64);
  std::vector<T> memory(128);
  auto* c = reinterpret_cast<typename A::Complex*>(memory.data());
  T* r = real.data();
  const int n[2] = {4, 4};
  CHECK(A::PlanManyR2c(2, n, 1, r, nullptr, 1, 0, c, nullptr, 1, 0, 0) ==
        nullptr);
  CHECK(A::PlanR2c1d(4, r, c, 0) == nullptr);
  CHECK(A::PlanR2c2d(4, 4, r, c, 0) == nullptr);
  CHECK(A::PlanManyC2r(2, n, 1, c, nullptr, 1, 0, r, nullptr, 1, 0, 0) ==
        nullptr);
  CHECK(A::PlanC2r1d(4, c, r, 0) == nullptr);
  CHECK(A::PlanC2r2d(4, 4, c, r, 0) == nullptr);
}

TEST_CASE_TEMPLATE("planner flags are accepted", T, float, double) {
  for (const unsigned flags :
       {HWYFFT_MEASURE, HWYFFT_ESTIMATE, HWYFFT_PATIENT, HWYFFT_EXHAUSTIVE,
        HWYFFT_ESTIMATE | HWYFFT_DESTROY_INPUT,
        HWYFFT_MEASURE | HWYFFT_PRESERVE_INPUT | HWYFFT_UNALIGNED,
        HWYFFT_CONSERVE_MEMORY}) {
    Problem p;
    p.n = {30};
    p.howmany = 2;
    p.flags = flags;
    CheckProblem<T>(p);  // also checks that the input is preserved
  }
}

TEST_CASE_TEMPLATE("arguments that do not matter", T, float, double) {
  using A = Api<T>;
  std::vector<T> memory(64, T{1});
  auto* x = reinterpret_cast<typename A::Complex*>(memory.data());
  const int n = 8;
  // The distances of a single transform.
  auto plan = A::PlanMany(1, &n, 1, x, nullptr, 1, 0, x + 8, nullptr, 1,
                          INT_MIN, HWYFFT_FORWARD, HWYFFT_ESTIMATE);
  REQUIRE(plan != nullptr);
  A::Execute(plan);
  CHECK(memory[16] == T{8});
  A::Destroy(plan);

  // An empty batch.
  plan = A::PlanMany(1, &n, 0, x, nullptr, 1, 8, x, nullptr, 1, 8,
                     HWYFFT_FORWARD, HWYFFT_ESTIMATE);
  REQUIRE(plan != nullptr);
  const std::vector<T> before = memory;
  A::Execute(plan);
  CHECK(memory == before);
  A::Destroy(plan);

  // Arrays that are not known yet.
  plan = A::Plan1d(8, nullptr, nullptr, HWYFFT_FORWARD, HWYFFT_MEASURE);
  REQUIRE(plan != nullptr);
  memory.assign(64, T{1});
  A::ExecuteDft(plan, x, x);
  CHECK(memory[0] == T{8});
  CHECK(memory[2] == T{0});
  A::Destroy(plan);

  A::Destroy(nullptr);
  A::Execute(nullptr);
  A::ExecuteDft(nullptr, x, x);
}

TEST_CASE_TEMPLATE("one input for the whole batch", T, float, double) {
  using A = Api<T>;
  std::vector<T> in = {1, 0, 2, 0, 3, 0};
  std::vector<T> out(6 * 5);
  const int n = 3;
  const auto plan = A::PlanMany(
      1, &n, 5, reinterpret_cast<typename A::Complex*>(in.data()), nullptr, 1,
      0, reinterpret_cast<typename A::Complex*>(out.data()), nullptr, 1, 3,
      HWYFFT_FORWARD, HWYFFT_ESTIMATE);
  REQUIRE(plan != nullptr);
  A::Execute(plan);
  for (size_t k = 0; k < 5; ++k) CHECK(out[6 * k] == T{6});
  A::Destroy(plan);
}

TEST_CASE_TEMPLATE("memory", T, float, double) {
  using A = Api<T>;
  for (const size_t n : {size_t{0}, size_t{1}, size_t{1000}}) {
    void* const pointers[] = {A::Malloc(n), A::AllocReal(n),
                              A::AllocComplex(n)};
    for (void* const p : pointers) {
      REQUIRE(p != nullptr);
      CHECK(reinterpret_cast<uintptr_t>(p) % 64 == 0);
      A::Free(p);
    }
  }
  CHECK(A::Malloc(SIZE_MAX) == nullptr);
  CHECK(A::AllocReal(SIZE_MAX / 2) == nullptr);
  CHECK(A::AllocComplex(SIZE_MAX / 8 + 2) == nullptr);
  A::Free(nullptr);
}

TEST_CASE_TEMPLATE("threads", T, float, double) {
  using A = Api<T>;
  // Plans whose scratch is on the stack and in the plan; Bluestein; 2D.
  const std::vector<int> sizes[] = {{16}, {101}, {4096}, {1009}, {60, 64}};
  constexpr int kThreads = 8;
  for (const std::vector<int>& n : sizes) {
    size_t size = 1;
    for (const int length : n) size *= static_cast<size_t>(length);
    Random random(size);
    std::vector<T> input(2 * size);
    for (T& v : input) v = static_cast<T>(random());
    const auto complex = [](const std::vector<T>& v) {
      return reinterpret_cast<typename A::Complex*>(const_cast<T*>(v.data()));
    };
    const auto make = [&n](typename A::Complex* in, typename A::Complex* out) {
      return A::PlanMany(static_cast<int>(n.size()), n.data(), 1, in, nullptr,
                         1, 0, out, nullptr, 1, 0, HWYFFT_FORWARD,
                         HWYFFT_ESTIMATE);
    };
    std::vector<T> expected(2 * size);
    const auto shared = make(complex(input), complex(expected));
    REQUIRE(shared != nullptr);
    A::Execute(shared);

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&] {
        std::vector<T> output(2 * size);
        for (int repeat = 0; repeat < 20; ++repeat) {
          output.assign(2 * size, T{0});
          A::ExecuteDft(shared, complex(input), complex(output));
          if (output != expected) ++failures;
          const auto own = make(complex(input), complex(output));
          output.assign(2 * size, T{0});
          A::Execute(own);
          if (output != expected) ++failures;
          A::Destroy(own);
        }
      });
    }
    for (std::thread& thread : threads) thread.join();
    CHECK(failures == 0);
    A::Destroy(shared);
  }
}
