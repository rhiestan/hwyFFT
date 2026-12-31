// Compares the speed of hwyFFT with other libraries, on one thread:
//
//   hwyfft_bench [--set=NAME] [--time=SECONDS] [--no-kiss] [NAME=LIBRARY ...]
//
// LIBRARY is a shared library with the FFTW3 interface, e.g.
// mkl=.../mkl_rt.2.dll. NAME of a set is part of the name of one, e.g. n101.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "hwyfft/hwyfft.h"

#ifdef HWYFFT_BENCH_KISSFFT
extern "C" {
void* kiss_bench_float_plan(const int* dims, int rank);
void kiss_bench_float_execute(void* plan, const void* in, void* out);
void kiss_bench_float_destroy(void* plan);
void* kiss_bench_double_plan(const int* dims, int rank);
void kiss_bench_double_execute(void* plan, const void* in, void* out);
void kiss_bench_double_destroy(void* plan);
}
#endif

namespace {

struct Case {
  const char* set;
  bool is_float;
  std::vector<int> dims;
  int howmany;
  bool is_real = false;      // r2c
  bool interleaved = false;  // the transforms of the batch

  // The distance of the transforms, in complex numbers.
  int Distance() const {
    int distance = 1;
    for (const int n : dims) distance *= n;
    return is_real ? distance / dims.back() * (dims.back() / 2 + 1) : distance;
  }
};

const std::vector<Case>& Cases() {
  static const std::vector<Case> cases = [] {
    std::vector<Case> c;
    for (const int howmany : {3, 11})
      c.push_back({"n101", false, {101}, howmany});
    const int sizes[][2] = {{512, 512}, {509, 509},   {500, 500}, {480, 640},
                            {384, 384}, {1024, 1024}, {251, 251}, {521, 521},
                            {600, 800}, {509, 512},   {512, 509}, {1021, 1021}};
    for (const auto& n : sizes) c.push_back({"2d", true, {n[0], n[1]}, 1});
    for (const int n :
         {1000, 1024, 1080, 2000, 2048, 4050, 5000, 8192, 10000, 16200, 32768,
          50000, 65536, 100000, 131072, 250000, 262144, 524288, 1000000}) {
      c.push_back({"smooth", false, {n}, 1});
    }
    c.push_back({"batch1024", true, {1024}, 64});
    for (const int howmany : {3, 11}) {
      c.push_back({"r2c101", false, {101}, howmany, true});
    }
    for (const int n :
         {1000, 1024, 5000, 8192, 10000, 65536, 100000, 1000000}) {
      c.push_back({"r2csmooth", false, {n}, 1, true});
    }
    for (const int n : {384, 500, 509, 512, 1024}) {
      c.push_back({"r2c2d", true, {n, n}, 1, true});
    }
    c.push_back({"r2cbatch1024", true, {1024}, 64, true});
    for (const bool interleaved : {true, false}) {
      const char* set = interleaved ? "interleaved" : "contiguous";
      for (const bool is_float : {true, false}) {
        for (const int n : {1000, 1024, 4000, 4096, 5000, 8192, 10007, 16384,
                            65536, 100000}) {
          c.push_back({set, is_float, {n}, 64, false, interleaved});
        }
      }
      c.push_back({set, true, {1024}, 64, true, interleaved});
      c.push_back({set, true, {16384}, 64, true, interleaved});
    }
    // Fewer than a vector has room for.
    for (const int n : {1024, 16384}) {
      c.push_back({"interleaved", true, {n}, 3, false, true});
      c.push_back({"interleaved", false, {n}, 3, false, true});
    }
    for (const int n : {2048, 4096, 5000, 8192}) {
      c.push_back({"large2d", true, {n, n}, 1});
      c.push_back({"large2d", false, {n, n}, 1});
    }
    return c;
  }();
  return cases;
}

void* LoadShared(const std::string& path) {
#if defined(_WIN32)
  return LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
#else
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

template <typename Fn>
Fn Find(void* library, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<Fn>(reinterpret_cast<void*>(
      GetProcAddress(static_cast<HMODULE>(library), name)));
#else
  return reinterpret_cast<Fn>(dlsym(library, name));
#endif
}

struct Library {
  std::string name;
  // Returns a function that transforms the data in place, or an empty one.
  std::function<std::function<void()>(const Case&, void*)> plan;
};

using PlanManyReal = void* (*)(int, const int*, int, void*, const int*, int,
                               int, void*, const int*, int, int, unsigned);
using PlanMany = void* (*)(int, const int*, int, void*, const int*, int, int,
                           void*, const int*, int, int, int, unsigned);

std::function<void()> PlanFftw(PlanMany plan_many, PlanManyReal plan_real,
                               void (*execute)(void*), void (*destroy)(void*),
                               const Case& c, void* data) {
  const int stride = c.interleaved ? c.howmany : 1;
  const int distance = c.interleaved ? 1 : c.Distance();
  const int real_distance = c.interleaved ? 1 : 2 * distance;
  const int rank = static_cast<int>(c.dims.size());
  void* plan = c.is_real
                   ? plan_real(rank, c.dims.data(), c.howmany, data, nullptr,
                               stride, real_distance, data, nullptr, stride,
                               distance, HWYFFT_MEASURE)
                   : plan_many(rank, c.dims.data(), c.howmany, data, nullptr,
                               stride, distance, data, nullptr, stride,
                               distance, HWYFFT_FORWARD, HWYFFT_MEASURE);
  if (plan == nullptr) return {};
  const std::shared_ptr<void> owner(plan, destroy);
  return [owner, execute] { execute(owner.get()); };
}

Library HwyFft() {
  return {"hwyFFT", [](const Case& c, void* data) {
            // The types of the functions differ only in those of pointers.
            const auto convert = [](auto to, auto f) {
              return reinterpret_cast<decltype(to)>(reinterpret_cast<void*>(f));
            };
            using Run = void (*)(void*);
            if (c.is_float) {
              return PlanFftw(
                  convert(PlanMany(), &hwyfftf_plan_many_dft),
                  convert(PlanManyReal(), &hwyfftf_plan_many_dft_r2c),
                  convert(Run(), &hwyfftf_execute),
                  convert(Run(), &hwyfftf_destroy_plan), c, data);
            }
            return PlanFftw(convert(PlanMany(), &hwyfft_plan_many_dft),
                            convert(PlanManyReal(), &hwyfft_plan_many_dft_r2c),
                            convert(Run(), &hwyfft_execute),
                            convert(Run(), &hwyfft_destroy_plan), c, data);
          }};
}

#ifdef HWYFFT_BENCH_KISSFFT
Library KissFft() {
  return {
      "KissFFT", [](const Case& c, void* data) -> std::function<void()> {
        if (c.is_real || c.interleaved) return {};
        size_t bytes = c.is_float ? 8 : 16;
        for (const int n : c.dims) bytes *= static_cast<size_t>(n);
        const int rank = static_cast<int>(c.dims.size());
        const std::shared_ptr<void> plan(
            c.is_float ? kiss_bench_float_plan(c.dims.data(), rank)
                       : kiss_bench_double_plan(c.dims.data(), rank),
            c.is_float ? kiss_bench_float_destroy : kiss_bench_double_destroy);
        const auto execute =
            c.is_float ? kiss_bench_float_execute : kiss_bench_double_execute;
        const int howmany = c.howmany;
        return [=] {
          for (int i = 0; i < howmany; ++i) {
            char* x = static_cast<char*>(data) + static_cast<size_t>(i) * bytes;
            execute(plan.get(), x, x);
          }
        };
      }};
}
#endif

double Seconds(const std::function<void()>& run, size_t repeat) {
  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < repeat; ++i) run();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string set;
  bool with_kiss = true;
  double time = 0.25;  // for each library and case
  std::vector<Library> libraries = {HwyFft()};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t equal = arg.find('=');
    if (arg.rfind("--set=", 0) == 0) {
      set = arg.substr(6);
    } else if (arg.rfind("--time=", 0) == 0) {
      time = atof(arg.c_str() + 7);
    } else if (arg == "--no-kiss") {
      with_kiss = false;
    } else if (equal == std::string::npos || arg[0] == '-') {
      fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 1;
    } else {
      void* library = LoadShared(arg.substr(equal + 1));
      if (library == nullptr) {
        fprintf(stderr, "Cannot load %s\n", arg.c_str() + equal + 1);
        return 1;
      }
      if (auto f = Find<void (*)(int)>(library, "MKL_Set_Num_Threads")) f(1);
      libraries.push_back(
          {arg.substr(0, equal), [library](const Case& c, void* data) {
             const std::string prefix = c.is_float ? "fftwf_" : "fftw_";
             const auto plan =
                 Find<PlanMany>(library, (prefix + "plan_many_dft").c_str());
             const auto execute =
                 Find<void (*)(void*)>(library, (prefix + "execute").c_str());
             const auto destroy = Find<void (*)(void*)>(
                 library, (prefix + "destroy_plan").c_str());
             const auto real = Find<PlanManyReal>(
                 library, (prefix + "plan_many_dft_r2c").c_str());
             if (!plan || !real || !execute || !destroy) {
               return std::function<void()>();
             }
             return PlanFftw(plan, real, execute, destroy, c, data);
           }});
    }
  }
#ifdef HWYFFT_BENCH_KISSFFT
  if (with_kiss) libraries.push_back(KissFft());
#else
  (void)with_kiss;
#endif

  // The rate is the usual one for FFTs, with 5 N log2 N operations.
  printf(
      "In place, forward, one thread. Microseconds (GFlop/s) for all "
      "batches.\n(i.: interleaved)\n%-32s",
      "");
  for (const Library& library : libraries) printf("%20s", library.name.c_str());
  printf("\n");
  for (const Case& c : Cases()) {
    if (std::string(c.set).find(set) == std::string::npos) continue;
    double n = 1.0;
    std::string label = c.is_real ? "r2c " : "";
    label += c.is_float ? "float " : "double ";
    for (const int dim : c.dims) {
      n *= dim;
      label += (label.back() == ' ' ? "" : "x") + std::to_string(dim);
    }
    if (c.howmany != 1) label += ", batch " + std::to_string(c.howmany);
    if (c.interleaved) label += " i.";
    const double log2n = std::log2(n);

    // The data is zero: it stays the same when it is transformed repeatedly,
    // and none of the libraries depends on the values.
    const size_t size =
        static_cast<size_t>(c.Distance()) * static_cast<size_t>(c.howmany) * 2;
    void* data = hwyfft_malloc(size * (c.is_float ? 4 : 8));
    if (data == nullptr) return 1;

    std::vector<std::function<void()>> runs;
    std::vector<size_t> repeats;
    std::vector<double> best;
    for (const Library& library : libraries) {
      runs.push_back(library.plan(c, data));
      best.push_back(1e30);
      repeats.push_back(1);
    }
    memset(data, 0, size * (c.is_float ? 4 : 8));
    // Alternating between the libraries spreads disturbances evenly.
    const int kRounds = size > size_t{1} << 25 ? 8 : 40;
    for (int round = -1; round < kRounds; ++round) {
      for (size_t i = 0; i < runs.size(); ++i) {
        if (!runs[i]) continue;
        if (round < 0) {
          const double target = time / kRounds;
          double seconds = Seconds(runs[i], 1);
          while (seconds < target / 2) {
            repeats[i] *= 2;
            seconds = Seconds(runs[i], repeats[i]);
          }
        } else {
          best[i] = std::min(best[i], Seconds(runs[i], repeats[i]) /
                                          static_cast<double>(repeats[i]));
        }
      }
    }
    printf("%-32s", label.c_str());
    for (size_t i = 0; i < runs.size(); ++i) {
      if (!runs[i]) {
        printf("%20s", "-");
      } else {
        printf("%12.2f (%5.1f)", best[i] * 1e6,
               (c.is_real ? 2.5e-9 : 5e-9) * n * log2n * c.howmany / best[i]);
      }
    }
    printf("\n");
    fflush(stdout);
    runs.clear();
    hwyfft_free(data);
  }
  return 0;
}
