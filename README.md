# hwyFFT

[![CI](https://github.com/rhiestan/hwyFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/rhiestan/hwyFFT/actions/workflows/ci.yml)

Fast Fourier transforms built on [Google Highway](https://github.com/google/highway),
with a C interface that follows FFTW3's.

- **Any length** from 1 up, including large primes, and any number of
  dimensions, with batches, strides, distances and embedded arrays, in place
  and out of place, in single and double precision.
- **SIMD chosen at runtime** by Highway: one library for all CPUs.
- **Thread-safe**: any function may be called from any thread at any time, and
  one plan may be executed by several threads at once. There is no global
  state, and the library creates no threads.
- **Permissive license** (BSD-3-Clause). Highway (Apache-2.0 or BSD-3-Clause)
  is the only dependency.

hwyFFT is an independent project. It is not affiliated with Google or with
FFTW, and contains no code of FFTW.

## Status

Version 0.2: complex and real transforms, tuned for x86-64 with AVX2. Speed has
not been measured on ARM64 or with AVX-512.

## Use

```c
#include <hwyfft/hwyfft.h>

hwyfft_complex* x = hwyfft_alloc_complex(n);
hwyfft_plan plan =
    hwyfft_plan_dft_1d(n, x, x, HWYFFT_FORWARD, HWYFFT_ESTIMATE);
/* fill x */
hwyfft_execute(plan);
hwyfft_destroy_plan(plan);
hwyfft_free(x);
```

`hwyfft_` is double precision, `hwyfftf_` single precision; both are in the
same library. The functions have the arguments and the meaning of the FFTW3
functions of the same name (see its
[manual](https://www.fftw.org/fftw3_doc/)):

| Function | |
|----------|-|
| `plan_many_dft`, `plan_dft_1d`, `plan_dft_2d` | complex transforms |
| `plan_many_dft_r2c`, `plan_dft_r2c_1d`, `plan_dft_r2c_2d` | real input |
| `plan_many_dft_c2r`, `plan_dft_c2r_1d`, `plan_dft_c2r_2d` | real output |
| `execute`, `execute_dft`, `execute_dft_r2c`, `execute_dft_c2r`, `destroy_plan` | |
| `malloc`, `alloc_real`, `alloc_complex`, `free` | aligned memory |

Transforms are unscaled. More about the arguments is in
[hwyfft.h](include/hwyfft/hwyfft.h). In these points hwyFFT promises more
than FFTW, or does it differently:

- Planning never touches the arrays, whatever the flags. The arrays may even
  be `NULL` if the plan is only used with `execute_dft`.
- Planning and destroying plans needs no lock.
- `execute_dft` takes arrays of any alignment that is valid for the element
  type.
- Out of place, the input is always preserved, also by c2r transforms of
  several dimensions.
- The planner flags are accepted and make no difference, except that with
  `HWYFFT_WISDOM_ONLY` there is never a plan, because there is no wisdom.
- Transforms in place may have different layouts for input and output.
- Invalid or unsupported arguments give a `NULL` plan. These include an output
  stride or distance of 0 and an `nembed` smaller than the length. Other
  layouts whose outputs overlap are not detected; their results are undefined.

There is no interface for wisdom, for threads, for the guru and the
real-to-real transforms, or for Fortran.

## Build

Needs CMake 3.18 and a C++20 compiler: Visual Studio 2022, GCC, Clang or
AppleClang. GCC 10 and Clang 11 (Debian 11) are the oldest versions tested.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
(cd build && ctest)
cmake --install build --prefix <prefix>
```

| Option | Default | |
|--------|---------|-|
| `BUILD_SHARED_LIBS` | `ON` | shared or static library |
| `HWYFFT_FFTW3_COMPAT` | `OFF` | install the compatibility package (below) |
| `HWYFFT_DOWNLOAD_HIGHWAY` | `ON` | download Highway 1.4.0 if `find_package(hwy)` finds none |
| `HWYFFT_BUILD_TESTS` | `ON` | (`OFF` as a subproject) |
| `HWYFFT_INSTALL` | `ON` | (`OFF` as a subproject) |
| `HWYFFT_WERROR` | `OFF` | warnings are errors |
| `HWYFFT_BUILD_BENCHMARKS` | `OFF` | build `hwyfft_bench` |

Then, in the project that uses it:

```cmake
find_package(hwyfft 0.2 REQUIRED)
target_link_libraries(my_app PRIVATE hwyfft::hwyfft)
```

Several configurations can be installed into the same prefix if their
libraries have different names, for example with `-DCMAKE_DEBUG_POSTFIX=d` and
`-DCMAKE_RELWITHDEBINFO_POSTFIX=rd`.

## In the place of FFTW

With `HWYFFT_FFTW3_COMPAT=ON`, a header `fftw3.h` and a CMake package `FFTW3`
are installed under `<prefix>/share/hwyfft/compat`, where they are only found
on request:

```sh
cmake -DFFTW3_DIR=<prefix>/share/hwyfft/compat/cmake ...
```

```cmake
find_package(FFTW3 REQUIRED)
target_link_libraries(my_app PRIVATE FFTW3::fftw3 FFTW3::fftw3f)
```

The header maps the names `fftw_*`, `fftwf_*` and `FFTW_*` to hwyFFT's with
macros, which also work for names that a program puts together
(`fftw_##name`). The program then calls `hwyfft_*` functions: hwyFFT defines
no `fftw_*` symbols and can be linked together with libraries that do, such
as MKL. `fftw_forget_wisdom` and `fftw_cleanup` exist and do nothing.

[FINUFFT](https://github.com/flatironinstitute/finufft) is built with this
package, without OpenMP, and its own tests are run in the CI (see
[test_finufft.sh](.github/scripts/test_finufft.sh)).

## SIMD targets

| Platform | Targets |
|----------|---------|
| x86-64 | SSE2, SSE4, AVX2 (with FMA), AVX-512 (`AVX3`) |
| ARM64 | NEON |

- With MSVC's own compiler, Highway has no AVX-512 (AVX2 is the best target),
  and on ARM64 no SIMD at all. `clang-cl` has both.
- SVE is not used.

The environment variable `HWYFFT_TARGET` selects one target by Highway's name
(`SSE2`, `SSE4`, `AVX2`, `AVX3`, `NEON`, ...), for tests. If it is not
available, there are no plans.

## Speed

Microseconds, lower is better: forward, in place, one thread, on an AMD Ryzen 9
5950X (AVX2) under Windows. MKL is version 2025.3, and may be faster on Intel
CPUs. KissFFT 131.1.0 was compiled with clang-cl like the first column.

| Transform | hwyFFT, clang-cl | hwyFFT, MSVC | MKL | KissFFT |
|-----------|-----------------:|-------------:|----:|--------:|
| double, 101, batch of 3 | 1.13 | 1.47 | 2.97 | 29.2 |
| double, 101, batch of 11 | 3.58 | 4.51 | 10.8 | 105 |
| double, 1000 | 2.19 | 3.08 | 2.47 | 7.42 |
| double, 1024 | 2.01 | 2.57 | 2.03 | 7.06 |
| double, 10000 | 23.8 | 31.3 | 34.5 | 98.2 |
| double, 100000 | 302 | 418 | 458 | 2205 |
| double, 524288 | 3382 | 3868 | 2717 | 21047 |
| double, 1000000 | 7399 | 8683 | 9803 | 47928 |
| float, 1024, batch of 64 | 60.4 | 81.7 | 61.1 | 407 |
| float, 500 x 500 | 460 | 633 | 785 | 3494 |
| float, 509 x 509 | 1691 | 1993 | 2717 | 230095 |
| float, 512 x 512 | 619 | 731 | 878 | 4939 |

The columns of hwyFFT come from separate runs on a computer that was also doing
other work, so differences of 10 % mean little; MKL's times are those
of the run with clang-cl. `hwyfft_bench` in [bench](bench) makes these measurements.

## Algorithms

A Stockham FFT with radix 4, 2, 3, 5, 7 and the other primes up to 31, and
the algorithms of Rader or Bluestein for lengths with larger prime factors.
Real transforms of even length use a complex one of half the length. SIMD vectors hold
the same element of several transforms: of a batch, of the columns of a
multi-dimensional transform, or of the parts of a long single transform, which
is split into two factors. Long lines that are not contiguous in memory are
copied to a buffer first, several at a time. [plan.h](src/plan.h) describes how it fits
together.

## Tests

The tests compare the results with a direct transform in double-double
arithmetic (about 106 bits), for all lengths up to 512, larger and prime
lengths, batches, strides, embedded arrays, several dimensions, unaligned and
in-place arrays, and check that nothing else is written. The relative root
mean square error must be below `eps * log2(N)`; so far it is less than 0.6
times that.

Every SIMD target is tested, AVX-512 in Intel's emulator SDE.

Further tests:

- [stress_test.cc](tests/stress_test.cc): many threads make, share, execute and
  destroy random plans, also with ThreadSanitizer.
- [oom_test.cc](tests/oom_test.cc): each allocation of planning fails in turn.
  There must be no plan and no leak, and executing a plan must always work. It
  runs with static libraries on Linux.
- [large_test.cc](tests/large_test.cc): strides and distances up to 2^31. Its
  transforms of up to 2^32 numbers need up to 64 GiB of memory, and only run
  on request: `hwyfft_tests --no-skip "--test-case=huge*"`.

[plan_fuzzer.cc](tests/fuzz/plan_fuzzer.cc) is a libFuzzer target for the
planning and execution functions. It is not part of the build; how to compile
it is described there.

## License

BSD-3-Clause, see [LICENSE](LICENSE).
