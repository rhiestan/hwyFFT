# Finds an installed hwyFFT: cmake -DCMAKE_PREFIX_PATH=<prefix>
cmake_minimum_required(VERSION 3.18)
project(hwyfft_consumer LANGUAGES C CXX)

find_package(hwyfft 0.1 REQUIRED)
# The compatibility package is in the same prefix, and must not be found
# there unless it is asked for.
find_package(FFTW3 QUIET CONFIG)
if(FFTW3_FOUND AND FFTW3_DIR MATCHES "hwyfft")
  message(FATAL_ERROR "find_package(FFTW3) found hwyFFT in ${FFTW3_DIR}")
endif()

add_executable(consumer consumer.c)
target_link_libraries(consumer PRIVATE hwyfft::hwyfft)
# A program in C may have to be linked as C++ if hwyfft is static.
set_target_properties(consumer PROPERTIES LINKER_LANGUAGE CXX)

enable_testing()
add_test(NAME consumer COMMAND consumer)
