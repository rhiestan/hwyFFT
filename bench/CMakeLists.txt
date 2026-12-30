# Benchmarks, for development only; they are not installed.
#
# Libraries with the FFTW3 interface, such as MKL, are loaded at run time.
# KissFFT is compiled in if its source directory is given.
set(HWYFFT_BENCH_KISSFFT_DIR "" CACHE PATH
    "Source directory of KissFFT, to compare with it")

add_executable(hwyfft_bench fft_bench.cc)
target_link_libraries(hwyfft_bench PRIVATE hwyfft hwyfft_options
                                           ${CMAKE_DL_LIBS})

if(HWYFFT_BENCH_KISSFFT_DIR)
  foreach(type float double)
    add_library(hwyfft_bench_kiss_${type} OBJECT kiss_wrapper.c)
    target_include_directories(hwyfft_bench_kiss_${type} PRIVATE
                               "${HWYFFT_BENCH_KISSFFT_DIR}")
    target_compile_definitions(hwyfft_bench_kiss_${type} PRIVATE
      kiss_fft_scalar=${type} KISS_BENCH_NAME=kiss_bench_${type}
      $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
    target_sources(hwyfft_bench PRIVATE
                   $<TARGET_OBJECTS:hwyfft_bench_kiss_${type}>)
  endforeach()
  target_compile_definitions(hwyfft_bench PRIVATE HWYFFT_BENCH_KISSFFT)
endif()
