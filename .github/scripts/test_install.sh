#!/usr/bin/env bash
# Tests an installation made by build_and_test.sh:
#
#   test_install.sh <shared|static> <configuration>...
#
# Builds and runs a program for each package (hwyfft, and FFTW3 from the
# compatibility package) in each of the configurations, and checks which
# symbols the libraries define.
set -euo pipefail

kind=$1
shift
source_dir=${HWYFFT_SOURCE_DIR:-hwyFFT}
prefix=$PWD/install-$kind
if command -v cygpath > /dev/null; then prefix=$(cygpath -m "$prefix"); fi

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# Symbols: nothing may clash with FFTW or with a library that contains it, and
# a shared library exports only the interface.

defined_symbols() {
  case "$(uname -s)" in
    Darwin) nm -gU "$1" 2> /dev/null | awk 'NF == 3 {print $3}' | sed 's/^_//' ;;
    Linux)
      if [ "$kind" = shared ]; then nm -D --defined-only "$1"; else nm -g --defined-only "$1"; fi |
        awk 'NF == 3 {print $3}'
      ;;
    *)
      if [ "$kind" = shared ]; then
        dumpbin -nologo -exports "$(cygpath -w "$1")" | tr -d '\r' |
          awk 'NF >= 4 && $1 ~ /^[0-9]+$/ && $3 ~ /^[0-9A-F]{8}$/ {print $4}'
      else
        dumpbin -nologo -symbols "$(cygpath -w "$1")" | tr -d '\r' |
          grep -E ' External +\|' | grep -v ' UNDEF ' | sed 's/.*| //'
      fi
      ;;
  esac
}

shopt -s nullglob
if [ "$kind" = shared ]; then
  libraries=("$prefix"/bin/hwyfft*.dll "$prefix"/lib*/libhwyfft*.so "$prefix"/lib*/libhwyfft*.dylib)
else
  libraries=("$prefix"/lib*/hwyfft*.lib "$prefix"/lib*/libhwyfft*.a)
fi
[ ${#libraries[@]} -gt 0 ] || fail "no libraries in $prefix"
for library in "${libraries[@]}"; do
  symbols=$(defined_symbols "$library")
  echo "$library: $(grep -c . <<< "$symbols") symbols"
  if grep -E '^_?fftwf?_' <<< "$symbols"; then
    fail "$library defines FFTW symbols"
  fi
  if [ "$kind" = shared ]; then
    if grep -vE '^hwyfftf?_' <<< "$symbols"; then
      fail "$library exports more than its interface"
    fi
    grep -qx hwyfft_plan_dft_1d <<< "$symbols" || fail "$library does not export the interface"
  fi
done

# ---------------------------------------------------------------------------
# find_package, with all configurations in the same prefix

export PATH="$PWD/install-$kind/bin:$PATH"
for config in "$@"; do
  cmake -S "$source_dir/tests/consumer" -B "consumer-$kind-$config" -G Ninja \
    -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$prefix"
  cmake --build "consumer-$kind-$config"
  ctest --test-dir "consumer-$kind-$config" --output-on-failure

  cmake -S "$source_dir/tests/compat_consumer" -B "compat-$kind-$config" -G Ninja \
    -DCMAKE_BUILD_TYPE="$config" -DFFTW3_DIR="$prefix/share/hwyfft/compat/cmake"
  cmake --build "compat-$kind-$config"
  ctest --test-dir "compat-$kind-$config" --output-on-failure
done
echo "Installation OK: $kind, $*"
