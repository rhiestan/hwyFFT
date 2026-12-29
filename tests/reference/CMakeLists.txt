# The reference transform, optimized in all configurations: it does most of
# the work of the tests. (A directory of its own, since these variables apply
# to directories. The runtime library stays that of the configuration.)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_RELEASE}")

# Nor is it instrumented when a sanitizer checks hwyFFT, for the same reason.
# (MSVC's linker does not mix objects that use std::vector with and without
# AddressSanitizer, so reference.cc does not use it.)
string(REGEX REPLACE "[-/]fsanitize[^ ]*" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

add_library(hwyfft_reference STATIC reference.cc)
target_include_directories(hwyfft_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(hwyfft_reference PRIVATE hwyfft_options)
