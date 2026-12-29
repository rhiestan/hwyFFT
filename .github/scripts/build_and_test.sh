#!/usr/bin/env bash
# Builds hwyFFT in one configuration, runs its tests and installs it:
#
#   build_and_test.sh <shared|static> <configuration> [CMake options...]
#
# from the directory with the hwyFFT checkout, in build-<kind>-<configuration>;
# the installation of all configurations goes to install-<kind>. The compiler
# is that of the environment (CC, CXX).
#
#   HWYFFT_SOURCE_DIR   the checkout (default: hwyFFT)
#   HWYFFT_JOBS         parallel jobs (default: all processors)
#   HWYFFT_SKIP_TESTS   not empty: only build and install
set -euo pipefail

kind=$1
config=$2
shift 2
source_dir=${HWYFFT_SOURCE_DIR:-hwyFFT}
jobs=${HWYFFT_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
build=build-$kind-$config
shared=OFF
if [ "$kind" = shared ]; then shared=ON; fi
tests=ON
if [ -n "${HWYFFT_SKIP_TESTS:-}" ]; then tests=OFF; fi

cmake -S "$source_dir" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE="$config" -DBUILD_SHARED_LIBS=$shared \
  -DCMAKE_DEBUG_POSTFIX=d -DCMAKE_RELWITHDEBINFO_POSTFIX=rd \
  -DHWYFFT_WERROR=ON -DHWYFFT_FFTW3_COMPAT=ON -DHWYFFT_BUILD_TESTS=$tests \
  "$@"
cmake --build "$build" -j "$jobs"
if [ $tests = ON ]; then
  ctest --test-dir "$build" --output-on-failure -j "$jobs"
fi
cmake --install "$build" --prefix "install-$kind"
