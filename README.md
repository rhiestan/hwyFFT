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

Version 0.1: complete complex transforms, tested for correctness. Speed has
not been tuned or measured yet; that comes with version 0.2.

**Real transforms (r2c, c2r) are declared but not supported yet**: their
planning functions return `NULL`.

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
| `plan_many_dft_r2c`, `plan_dft_r2c_1d`, `plan_dft_r2c_2d`, `plan_many_dft_c2r`, `plan_dft_c2r_1d`, `plan_dft_c2r_2d` | real transforms (not supported yet) |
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
- Out of place, the input is always preserved.
- The planner flags are accepted and make no difference, except that with
  `HWYFFT_WISDOM_ONLY` there is never a plan, because there is no wisdom.
- Transforms in place may have different layouts for input and output.
- Invalid or unsupported arguments give a `NULL` plan. These include layouts
  that put several outputs into the same place.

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

Then, in the project that uses it:

```cmake
find_package(hwyfft 0.1 REQUIRED)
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

## Algorithms

A Stockham FFT with radix 4, 2, 3, 5, 7 and the other primes up to 31, and
Bluestein's algorithm for lengths with larger prime factors. SIMD vectors hold
the same element of several transforms: of a batch, of the columns of a
multi-dimensional transform, or of the parts of a long single transform, which
is split into two factors. [plan.h](src/plan.h) describes how it fits
together.

## Tests

The tests compare the results with a direct transform in double-double
arithmetic (about 106 bits), for all lengths up to 512, larger and prime
lengths, batches, strides, embedded arrays, several dimensions, unaligned and
in-place arrays, and check that nothing else is written. The relative root
mean square error must be below `eps * log2(N)`; so far it is less than half
of that.

Every SIMD target is tested, AVX-512 in Intel's emulator SDE.

## License

BSD-3-Clause, see [LICENSE](LICENSE).
