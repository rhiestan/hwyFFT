// What happens when there is not enough memory: planning returns NULL, without
// a leak, whichever allocation fails, and executing a plan always works.
//
//   oom_test <float|double>
//
// This needs control over malloc and operator new of the library:
//   - 64-bit Linux, static library: the linker's --wrap (see CMakeLists.txt);
//   - MSVC, debug configuration with _ITERATOR_DEBUG_LEVEL=0: the hook of the
//     debug version of the C runtime. (With the default, constructors of the
//     standard containers that are noexcept allocate, and end the program if
//     that fails.)
// Elsewhere the test is skipped (exit code 77).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <new>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#endif

#include "plan_problem.h"

namespace {

// Which allocations of this thread fail; they are only counted, and only fail,
// while `active`.
struct Injection {
  bool active = false;
  long long count = 0;              // allocations so far
  long long live = 0;               // allocated and not freed
  long long first = -1, last = -1;  // the numbers of those that fail
  unsigned one_in = 0;              // not 0: one in so many fails, at random
  unsigned state = 1;
};
thread_local Injection injection;

// Whether the next allocation is to succeed.
[[maybe_unused]] bool Allow() {
  Injection& i = injection;
  if (!i.active) return true;
  const long long number = i.count++;
  bool fail = number >= i.first && number <= i.last;
  if (i.one_in != 0) {
    i.state = i.state * 1664525u + 1013904223u;
    fail = (i.state >> 16) % i.one_in == 0;
  }
  if (!fail) ++i.live;
  return !fail;
}

[[maybe_unused]] void Freed() {
  if (injection.active) --injection.live;
}

// Allocations number first..last of the calls in its scope fail.
class Inject {
 public:
  Inject(long long first, long long last) {
    injection.count = 0;
    injection.first = first;
    injection.last = last;
    injection.active = true;
  }
  ~Inject() { injection.active = false; }
};
constexpr long long kAll = 1LL << 60;

}  // namespace

#if defined(HWYFFT_TEST_WRAP_MALLOC)
// The linker replaces calls of f by __wrap_f, and __real_f by f. The last
// three are operator new(size_t), operator delete(void*) and operator
// delete(void*, size_t).
extern "C" {
void* __real_malloc(size_t size);
void __real_free(void* p);
void* __real__Znwm(size_t size);
void __real__ZdlPv(void* p);
void __real__ZdlPvm(void* p, size_t size);

void* __wrap_malloc(size_t size);
void* __wrap_malloc(size_t size) {
  return Allow() ? __real_malloc(size) : nullptr;
}
void __wrap_free(void* p);
void __wrap_free(void* p) {
  if (p != nullptr) Freed();
  __real_free(p);
}
void* __wrap__Znwm(size_t size);
void* __wrap__Znwm(size_t size) {
  if (!Allow()) throw std::bad_alloc();
  return __real__Znwm(size);
}
void __wrap__ZdlPv(void* p);
void __wrap__ZdlPv(void* p) {
  if (p != nullptr) Freed();
  __real__ZdlPv(p);
}
void __wrap__ZdlPvm(void* p, size_t size);
void __wrap__ZdlPvm(void* p, size_t size) {
  if (p != nullptr) Freed();
  __real__ZdlPvm(p, size);
}
}

static void InstallHook() {}
#elif defined(_DEBUG) && _ITERATOR_DEBUG_LEVEL == 0
static int Hook(int type, void* p, size_t, int block, long,
                const unsigned char*, int) {
  if (block == _CRT_BLOCK) return 1;
  if (type == _HOOK_ALLOC) return Allow() ? 1 : 0;
  if (type == _HOOK_FREE && p != nullptr) Freed();
  return 1;
}
static void InstallHook() {
  // No dialog if the program fails.
  _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
  _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
  _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
  _CrtSetAllocHook(&Hook);
}
#else
static void InstallHook() {}
#endif

namespace {

std::atomic<int> failures{0};

void Expect(bool condition, const PlanProblem& p, const char* what,
            long long number = -1) {
  if (condition) return;
  if (++failures > 20) return;
  printf("FAILED: %s; kind %d, n =", what, static_cast<int>(p.kind));
  for (const int n : p.n) printf(" %d", n);
  printf(", howmany %d, in place %d, interleaved %d %d, allocation %lld\n",
         p.howmany, p.in_place, p.in_interleaved, p.out_interleaved, number);
}

long long total_allocations = 0;

// Lets each allocation of planning fail in turn: only that one, or all from
// there on.
template <typename T>
void TestPlanning(const PlanProblem& p) {
  using Api = PlanApi<T>;
  PlanArrays<T> arrays(p);
  const std::vector<T> input = arrays.x;
  std::vector<T> expected;
  for (const bool only_one : {true, false}) {
    for (long long k = 0;; ++k) {
      injection.live = 0;
      typename Api::Plan plan;
      {
        const Inject inject(k, only_one ? k : kAll);
        plan = MakePlan<T>(p, arrays.in(), arrays.out());
      }
      Expect(SameBits(arrays.x, input), p, "array changed", k);
      const bool failed = injection.count > k;
      if (failed) {
        Expect(plan == nullptr, p, "a plan in spite of the failure", k);
        Expect(injection.live == 0, p, "leak", k);
      } else {
        Expect(plan != nullptr, p, "no plan", k);
        total_allocations += injection.count;
      }
      if (plan != nullptr) {
        // One thread needs no memory to execute a plan.
        {
          const Inject inject(0, kAll);
          Api::Execute(plan);
          Expect(injection.count == 0, p, "allocation in execute");
        }
        if (expected.empty()) expected = arrays.result();
        Expect(SameBits(arrays.result(), expected), p, "different result");
        arrays.Fill();
        {
          const Inject inject(-1, -1);
          Api::Destroy(plan);
        }
        Expect(injection.live == 0, p, "leak after destroy");
      }
      if (!failed) break;
    }
  }
}

// Several threads execute one plan and make their own, while allocations fail
// in all of them.
template <typename T>
void TestThreads(const PlanProblem& p, unsigned one_in) {
  using Api = PlanApi<T>;
  constexpr int kThreads = 8;
  PlanArrays<T> first(p);
  const auto shared = MakePlan<T>(p, first.in(), first.out());
  Expect(shared != nullptr, p, "no plan");
  Api::Execute(shared);

  std::atomic<int> waiting{kThreads};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      PlanArrays<T> arrays(p);
      injection.one_in = one_in;
      injection.state = static_cast<unsigned>(t);
      --waiting;
      while (waiting != 0) std::this_thread::yield();
      for (int repeat = 0; repeat < 40; ++repeat) {
        arrays.Fill();
        {
          const Inject inject(0, kAll);
          Api::ExecuteOn(p.kind, shared, arrays.in(), arrays.out());
        }
        Expect(SameBits(arrays.result(), first.result()), p,
               "different result in a thread");
        if (repeat % 4 != 0) continue;
        arrays.Fill();
        injection.live = 0;
        {
          const Inject inject(0, kAll);
          const auto own = MakePlan<T>(p, arrays.in(), arrays.out());
          if (own != nullptr) {
            Api::Execute(own);
            Api::Destroy(own);
            injection.active = false;
            Expect(SameBits(arrays.result(), first.result()), p,
                   "different result of an own plan");
          }
        }
        Expect(injection.live == 0, p, "leak in a thread");
      }
      injection.one_in = 0;
    });
  }
  for (std::thread& thread : threads) thread.join();
  Api::Destroy(shared);
}

template <typename T>
void TestAll() {
  using Api = PlanApi<T>;
  {
    const PlanProblem none;
    const Inject inject(0, kAll);
    void* const pointers[] = {Api::Malloc(100), Api::AllocReal(100),
                              Api::AllocComplex(100)};
    injection.active = false;
    for (const void* p : pointers) {
      Expect(p == nullptr, none, "memory in spite of the failure");
    }
  }
  std::minstd_rand random(sizeof(T));
  for (int i = 0; i < 150; ++i) TestPlanning<T>(RandomPlanProblem(random, 256));

  // Those with scratch that is not on the stack, for which the threads
  // compete, and a small one.
  for (const PlanProblem& p : std::vector<PlanProblem>{
           {PlanKind::kC2c, {4096}, 3},
           {PlanKind::kC2c, {5003}, 1},
           {PlanKind::kC2c, {90, 64}, 2, true, false, true},
           {PlanKind::kR2c, {10007}, 1},
           {PlanKind::kC2r, {60, 101}, 2},
           {PlanKind::kC2c, {16}, 4}}) {
    for (const unsigned one_in : {0u, 2u, 20u}) TestThreads<T>(p, one_in);
  }
}

}  // namespace

int main(int argc, char** argv) {
  InstallHook();
  {
    const Inject inject(-1, -1);
    hwyfft_free(hwyfft_malloc(1));
  }
  if (injection.count == 0) {
    printf("Skipped: no control over the allocations in this build\n");
    return 77;
  }
  const bool is_float = argc > 1 && strcmp(argv[1], "float") == 0;
  is_float ? TestAll<float>() : TestAll<double>();
  printf("%lld allocations failed in two ways each, %d failures\n",
         total_allocations / 2, failures.load());
  return failures == 0 ? 0 : 1;
}
