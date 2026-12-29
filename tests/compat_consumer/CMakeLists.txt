# Finds the compatibility package of an installed hwyFFT:
#   cmake -DFFTW3_DIR=<prefix>/share/hwyfft/compat/cmake
cmake_minimum_required(VERSION 3.21)
project(hwyfft_compat_consumer LANGUAGES CXX)

find_package(FFTW3 3.3 REQUIRED)

add_executable(fftw3_test fftw3_test.cc)
target_compile_features(fftw3_test PRIVATE cxx_std_17)
target_link_libraries(fftw3_test PRIVATE FFTW3::fftw3 FFTW3::fftw3f)

enable_testing()
add_test(NAME fftw3_test COMMAND fftw3_test)
