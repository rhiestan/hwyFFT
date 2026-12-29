add_library(hwyfft
  api.cc
  kernels_f32.cc
  kernels_f64.cc
  memory.cc
  plan.cc
  target.cc
)
add_library(hwyfft::hwyfft ALIAS hwyfft)

target_include_directories(hwyfft
  PUBLIC  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  # Highway's foreach_target re-includes sources as "src/<file>".
  PRIVATE ${PROJECT_SOURCE_DIR}
)
# glibc before 2.34 has the functions behind std::mutex in a library of its
# own, and without it libstdc++ silently does not lock.
find_package(Threads REQUIRED)
# hwyfft_options only applies to building hwyfft, not to its users (and is
# not exported).
target_link_libraries(hwyfft PRIVATE hwy::hwy Threads::Threads
                                     $<BUILD_INTERFACE:hwyfft_options>)
target_compile_definitions(hwyfft
  PRIVATE HWYFFT_BUILDING
  # Skip SIMD targets that only add instructions of no use here (they would
  # cost compile time), and those with vectors of unknown length, for which
  # there are no tests.
  PRIVATE "HWY_DISABLED_TARGETS=(HWY_SSSE3|HWY_AVX3_DL|HWY_AVX3_ZEN4|HWY_AVX3_SPR|HWY_AVX10_2|HWY_NEON_BF16|HWY_SVE|HWY_SVE2|HWY_SVE_256|HWY_SVE2_128|HWY_RVV)"
)
set_target_properties(hwyfft PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON
)

# A shared library exports the C interface and nothing else, in particular
# not the symbols of the Highway in it, which another one in the same process
# could replace.
if(BUILD_SHARED_LIBS)
  target_compile_definitions(hwyfft PRIVATE HWYFFT_SHARED_BUILD)
  if(APPLE)
    target_link_options(hwyfft PRIVATE "LINKER:-exported_symbol,_hwyfft*")
  elseif(UNIX)
    set(_map "${CMAKE_CURRENT_SOURCE_DIR}/hwyfft.map")
    target_link_options(hwyfft PRIVATE "LINKER:--version-script=${_map}")
    set_target_properties(hwyfft PROPERTIES LINK_DEPENDS "${_map}")
    # libstdc++ only has weak references to glibc's library for threads (see
    # above), for which the linker may leave it out (--as-needed). A program
    # that starts to use threads after it has loaded hwyfft needs it.
    if(CMAKE_THREAD_LIBS_INIT)
      target_link_libraries(hwyfft PRIVATE
        "-Wl,--push-state,--no-as-needed" ${CMAKE_THREAD_LIBS_INIT}
        "-Wl,--pop-state")
    endif()
  endif()
endif()

# fftw3.h in the build tree: for the tests, and for projects that contain
# hwyFFT as a subdirectory.
if(HWYFFT_FFTW3_COMPAT)
  add_library(hwyfft_fftw3 INTERFACE)
  add_library(hwyfft::fftw3 ALIAS hwyfft_fftw3)
  target_include_directories(hwyfft_fftw3
    INTERFACE "${PROJECT_SOURCE_DIR}/compat")
  target_link_libraries(hwyfft_fftw3 INTERFACE hwyfft)
endif()
