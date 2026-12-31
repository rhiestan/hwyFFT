// Many threads make, execute, share and destroy different plans at once. Most
// useful with ThreadSanitizer.
//
//   stress_test [operations per thread] [threads] [seed]
#include <stdio.h>
#include <stdlib.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "plan_problem.h"

namespace {

constexpr size_t kProblems = 24;
constexpr size_t kSlots = 6;

// A plan that is destroyed by the last thread that uses it.
template <typename T>
struct SharedPlan {
  explicit SharedPlan(size_t number, const PlanProblem& p)
      : problem(number),
        arrays(p),
        plan(MakePlan<T>(p, arrays.in(), arrays.out())) {}
  ~SharedPlan() { PlanApi<T>::Destroy(plan); }
  SharedPlan(const SharedPlan&) = delete;
  SharedPlan& operator=(const SharedPlan&) = delete;

  size_t problem;
  PlanArrays<T> arrays;
  typename PlanApi<T>::Plan plan;
};

template <typename T>
class Stress {
 public:
  explicit Stress(unsigned seed) {
    std::minstd_rand random(seed);
    for (size_t i = 0; i < kProblems; ++i) {
      problems_.push_back(RandomPlanProblem(random, 5003));
    }
  }

  // The results of new plans for some problems, beginning with number `first`;
  // empty for the others.
  std::vector<std::vector<T>> RunSome(size_t first) {
    std::vector<std::vector<T>> results(kProblems);
    for (size_t i = 0; i < kProblems / 3; ++i) {
      const size_t number = (first + i) % kProblems;
      results[number] = RunNew(number);
    }
    return results;
  }

  // Compares the results of all threads with each other and keeps them as the
  // expected ones.
  void Expect(const std::vector<std::vector<std::vector<T>>>& results) {
    expected_.resize(kProblems);
    for (size_t i = 0; i < kProblems; ++i) {
      for (const auto& of_thread : results) {
        if (of_thread[i].empty()) continue;
        if (expected_[i].empty()) expected_[i] = of_thread[i];
        Check(i, of_thread[i]);
      }
      if (expected_[i].empty()) expected_[i] = RunNew(i);
      if (expected_[i].empty()) ++failures;
    }
  }

  void Operation(std::minstd_rand& random) {
    const size_t number = random() / 7 % kProblems;
    const size_t slot = random() / 7 % kSlots;
    switch (random() / 7 % 8) {
      case 0:
      case 1:
        Check(number, RunNew(number));
        return;
      case 2: {
        auto plan = std::make_shared<SharedPlan<T>>(number, problems_[number]);
        if (plan->plan == nullptr) ++failures;
        const std::lock_guard<std::mutex> lock(mutex_);
        slots_[slot].swap(plan);
        return;  // destroys the old plan, unless another thread uses it
      }
      default: {
        std::shared_ptr<SharedPlan<T>> plan;
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          plan = slots_[slot];
        }
        if (plan == nullptr) return;
        const PlanProblem& p = problems_[plan->problem];
        PlanArrays<T> arrays(p);
        for (int repeat = 0; repeat < 3; ++repeat) {
          arrays.Fill();
          PlanApi<T>::ExecuteOn(p.kind, plan->plan, arrays.in(), arrays.out());
          Check(plan->problem, arrays.result());
        }
      }
    }
  }

  std::atomic<int> failures{0};

 private:
  std::vector<T> RunNew(size_t number) {
    const PlanProblem& p = problems_[number];
    PlanArrays<T> arrays(p);
    const auto plan = MakePlan<T>(p, arrays.in(), arrays.out());
    if (plan == nullptr) return {};
    PlanApi<T>::Execute(plan);
    PlanApi<T>::Destroy(plan);
    return arrays.result();
  }

  void Check(size_t number, const std::vector<T>& result) {
    if (result.empty() || !SameBits(result, expected_[number])) ++failures;
  }

  std::vector<PlanProblem> problems_;
  std::vector<std::vector<T>> expected_;
  std::mutex mutex_;  // of slots_
  std::shared_ptr<SharedPlan<T>> slots_[kSlots];
};

// Runs function(t) in all threads t at the same time.
template <typename Function>
void RunThreads(int count, const Function& function) {
  std::atomic<int> waiting{count};
  std::vector<std::thread> threads;
  for (int t = 0; t < count; ++t) {
    threads.emplace_back([&, t] {
      --waiting;
      while (waiting != 0) std::this_thread::yield();
      function(t);
    });
  }
  for (std::thread& thread : threads) thread.join();
}

}  // namespace

int main(int argc, char** argv) {
  const int operations = argc > 1 ? atoi(argv[1]) : 150;
  const int count = argc > 2 ? atoi(argv[2]) : 8;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(atoi(argv[3])) : 1;
  Stress<float> f32(seed);
  Stress<double> f64(seed + 1);

  // No function of the library has been called yet: the threads also compete
  // for its initialization.
  std::vector<std::vector<std::vector<float>>> results_f32(
      static_cast<size_t>(count));
  std::vector<std::vector<std::vector<double>>> results_f64(
      static_cast<size_t>(count));
  RunThreads(count, [&](int t) {
    const size_t i = static_cast<size_t>(t);
    if (t % 2 == 0) results_f32[i] = f32.RunSome(5 * i);
    results_f64[i] = f64.RunSome(3 * i);
    if (t % 2 != 0) results_f32[i] = f32.RunSome(5 * i);
  });
  f32.Expect(results_f32);
  f64.Expect(results_f64);

  RunThreads(count, [&](int t) {
    std::minstd_rand random(seed * 1000 + static_cast<unsigned>(t) + 1);
    for (int i = 0; i < operations; ++i) {
      if (random() / 7 % 2 == 0) {
        f32.Operation(random);
      } else {
        f64.Operation(random);
      }
    }
  });
  const int failures = f32.failures + f64.failures;
  printf("%d threads, %d operations each: %d failures\n", count, operations,
         failures);
  return failures == 0 ? 0 : 1;
}
