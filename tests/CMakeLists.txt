# doctest: only its header is used, not its build.
include(FetchContent)
FetchContent_Declare(doctest
  GIT_REPOSITORY https://github.com/doctest/doctest.git
  GIT_TAG v2.5.3
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR header-only)
FetchContent_MakeAvailable(doctest)
find_package(Threads REQUIRED)

add_subdirectory(reference)

add_executable(hwyfft_tests
  api_test.cc
  dft_test.cc
  large_test.cc
  main.cc
  real_test.cc
  test_util.cc
)
target_include_directories(hwyfft_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_link_libraries(hwyfft_tests PRIVATE
  hwyfft::hwyfft hwyfft_options hwyfft_reference Threads::Threads)

add_executable(c_header_test c_header_test.c)
target_link_libraries(c_header_test PRIVATE hwyfft::hwyfft hwyfft_options)
set_target_properties(c_header_test PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME c_header_test COMMAND c_header_test)

# Programs without doctest: in one of them the first use of the library is in
# several threads, in the other one allocations fail.
add_executable(stress_test stress_test.cc)
target_link_libraries(stress_test PRIVATE
  hwyfft::hwyfft hwyfft_options Threads::Threads)
add_test(NAME stress_test COMMAND stress_test)

add_executable(oom_test oom_test.cc)
target_link_libraries(oom_test PRIVATE
  hwyfft::hwyfft hwyfft_options Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT BUILD_SHARED_LIBS
   AND CMAKE_SIZEOF_VOID_P EQUAL 8)
  target_compile_definitions(oom_test PRIVATE HWYFFT_TEST_WRAP_MALLOC)
  target_link_options(oom_test PRIVATE
    "LINKER:--wrap=malloc" "LINKER:--wrap=free" "LINKER:--wrap=_Znwm"
    "LINKER:--wrap=_ZdlPv" "LINKER:--wrap=_ZdlPvm")
endif()
foreach(type IN ITEMS float double)
  add_test(NAME oom_test_${type} COMMAND oom_test ${type})
  set_tests_properties(oom_test_${type} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

if(HWYFFT_FFTW3_COMPAT)
  add_executable(fftw3_test compat_consumer/fftw3_test.cc)
  target_link_libraries(fftw3_test PRIVATE hwyfft::fftw3 hwyfft_options)
  add_test(NAME fftw3_test COMMAND fftw3_test)
endif()

# ---------------------------------------------------------------------------
# hwyfft_tests runs once for each SIMD target in HWYFFT_TEST_TARGETS, with the
# environment variable HWYFFT_TARGET set, which makes the library use that
# target or make no plans at all. The tests are named <target>.<part> and
# labeled target_<target>, e.g. ctest -L target_SSE4.
#
# A target that this CPU or this compiler does not have is skipped, unless
# HWYFFT_REQUIRE_TARGETS is on: then it fails, so that no target is left out
# by mistake. The AVX-512 target (AVX3) runs in Intel SDE (the Software
# Development Emulator) if that is given in HWYFFT_SDE.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|x86|i[3-6]86)$")
  set(_targets "SSE2;SSE4;AVX2;AVX3")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|AARCH64|arm64|ARM64)$")
  set(_targets "NEON_WITHOUT_AES;NEON")
else()
  set(_targets "")
endif()
set(HWYFFT_TEST_TARGETS "${_targets}" CACHE STRING
    "SIMD targets to run the tests on (HWYFFT_TARGET names)")
option(HWYFFT_REQUIRE_TARGETS
       "Fail instead of skipping the tests of unavailable SIMD targets" OFF)
set(HWYFFT_SDE "" CACHE FILEPATH
    "Intel SDE executable, to run the AVX-512 tests on other CPUs")
set(HWYFFT_SDE_CPU "-skx" CACHE STRING
    "SDE option selecting the emulated CPU")

# Parts that run in parallel: test cases by their names; the last part has all
# others.
set(_parts batches_f32 batches_f64 single_f32 single_f64 long_f32 long_f64
           larger long_lines layouts real_f32
           real_f64 real_layouts rest)
set(_filter_batches_f32 "batches of all lengths*<float>")
set(_filter_batches_f64 "batches of all lengths*<double>")
set(_filter_single_f32 "single transforms*<float>")
set(_filter_single_f64 "single transforms*<double>")
set(_filter_long_f32 "very long transforms*<float>")
set(_filter_long_f64 "very long transforms*<double>")
set(_filter_larger "larger lengths")
set(_filter_long_lines "long lines*")
set(_filter_layouts
    "every batch size,strides and distances,two dimensions,nembed")
set(_filter_real_f32 "real: all lengths*<float>")
set(_filter_real_f64 "real: all lengths*<double>")
set(_filter_real_layouts
    "real: every*,real: strides*,real: several*,real: nembed")
set(_filter_rest "batches of all lengths*,single transforms*,\
very long transforms*,${_filter_larger},${_filter_long_lines},${_filter_layouts},\
real: all lengths*,${_filter_real_layouts}")

foreach(target IN LISTS HWYFFT_TEST_TARGETS)
  set(_launcher "")
  if(HWYFFT_SDE AND target STREQUAL "AVX3")
    set(_launcher "${HWYFFT_SDE}" ${HWYFFT_SDE_CPU} --)
  endif()
  foreach(part IN LISTS _parts)
    set(_option --test-case)
    if(part STREQUAL "rest")
      set(_option --test-case-exclude)
    endif()
    set(_name ${target}.${part})
    add_test(NAME ${_name}
      COMMAND ${_launcher} $<TARGET_FILE:hwyfft_tests>
              "${_option}=${_filter_${part}}")
    set_tests_properties(${_name} PROPERTIES
      ENVIRONMENT "HWYFFT_TARGET=${target}"
      LABELS "target_${target}"
      TIMEOUT 3000)
    if(NOT HWYFFT_REQUIRE_TARGETS)
      set_tests_properties(${_name} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endforeach()
endforeach()

# The target that the library chooses by itself, and a name it does not know.
add_test(NAME automatic_target COMMAND hwyfft_tests "--test-case=unaligned*")
add_test(NAME unknown_target COMMAND hwyfft_tests)
set_tests_properties(unknown_target PROPERTIES
  ENVIRONMENT "HWYFFT_TARGET=AVX"
  PASS_REGULAR_EXPRESSION "HWYFFT_TARGET=AVX is not available")
