#!/usr/bin/env bash
# Builds FINUFFT with hwyFFT in the place of FFTW and runs FINUFFT's tests:
#
#   test_finufft.sh <FINUFFT source> <hwyFFT installation> [CMake options...]
#
# Without OpenMP: hwyFFT has no threads interface, which FINUFFT uses then.
set -euo pipefail

finufft=$1
prefix=$(cd "$2" && pwd)
shift 2
source_dir=$(cd "${HWYFFT_SOURCE_DIR:-hwyFFT}" && pwd)
jobs=${HWYFFT_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
build=${FINUFFT_BUILD_DIR:-build-finufft}
path=$prefix/bin
if command -v cygpath > /dev/null; then
  prefix=$(cygpath -m "$prefix")
  source_dir=$(cygpath -m "$source_dir")
fi

cmake -S "$finufft" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFINUFFT_USE_OPENMP=OFF -DFINUFFT_USE_DUCC0=OFF -DFINUFFT_BUILD_TESTS=ON \
  "-DFINUFFT_FFTW_LIBRARIES=FFTW3::fftw3;FFTW3::fftw3f" \
  "-DCMAKE_PROJECT_FINUFFT_INCLUDE=$source_dir/tests/finufft/find_fftw3.cmake" \
  "-DCMAKE_PROJECT_finufft_INCLUDE=$source_dir/tests/finufft/find_fftw3.cmake" \
  -DFFTW3_DIR="$prefix/share/hwyfft/compat/cmake" "$@"
cmake --build "$build" -j "$jobs"

# It must be hwyFFT's header that FINUFFT was compiled with.
if ! grep -q "hwyfft.compat.include" "$build/build.ninja"; then
  echo "ERROR: FINUFFT was not built with hwyFFT" >&2
  exit 1
fi
export PATH="$path:$PATH"
ctest --test-dir "$build" --output-on-failure -j "$jobs"
