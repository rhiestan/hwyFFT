# hwyFFT: fast Fourier transforms built on Google Highway.
cmake_minimum_required(VERSION 3.18)
project(hwyfft VERSION 0.2.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# PROJECT_IS_TOP_LEVEL needs CMake 3.21.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(HWYFFT_IS_TOP_LEVEL ON)
else()
  set(HWYFFT_IS_TOP_LEVEL OFF)
endif()

option(HWYFFT_BUILD_TESTS "Build the unit tests" ${HWYFFT_IS_TOP_LEVEL})
option(HWYFFT_BUILD_BENCHMARKS "Build the benchmarks" OFF)
option(BUILD_SHARED_LIBS "Build hwyfft as a shared library" ON)
option(HWYFFT_INSTALL "Generate the install target" ${HWYFFT_IS_TOP_LEVEL})
option(HWYFFT_FFTW3_COMPAT
       "Provide fftw3.h and the FFTW3 CMake package on top of hwyfft" OFF)
option(HWYFFT_DOWNLOAD_HIGHWAY
       "Download Highway if find_package does not find it" ON)
option(HWYFFT_WERROR "Treat compiler warnings as errors" OFF)
option(HWYFFT_CLANG_TIDY "Run clang-tidy (checks in .clang-tidy) while compiling"
       OFF)

include(GNUInstallDirs)

# Put all executables and DLLs in one directory so that the tests find
# hwyfft.dll on Windows.
if(HWYFFT_IS_TOP_LEVEL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
endif()

# ---------------------------------------------------------------------------
# Highway: the target hwy::hwy of the enclosing project, an installed package,
# or a download. To build a local checkout of Highway instead, set
# FETCHCONTENT_SOURCE_DIR_HIGHWAY and CMAKE_DISABLE_FIND_PACKAGE_hwy=ON.
set(HWYFFT_HWY_VERSION 1.4.0)
if(NOT TARGET hwy::hwy AND NOT TARGET hwy)
  find_package(hwy ${HWYFFT_HWY_VERSION} CONFIG QUIET)
  if(hwy_FOUND)
    message(STATUS "hwyFFT: using Highway ${hwy_VERSION} in ${hwy_DIR}")
  elseif(HWYFFT_DOWNLOAD_HIGHWAY)
    message(STATUS "hwyFFT: building Highway ${HWYFFT_HWY_VERSION}")
    include(FetchContent)
    set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "" FORCE)
    FetchContent_Declare(highway
      GIT_REPOSITORY https://github.com/google/highway.git
      GIT_TAG ${HWYFFT_HWY_VERSION}
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(highway)
    # Only what hwyfft needs, not Highway's test support and tools.
    set_property(DIRECTORY "${highway_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL ON)
  else()
    message(FATAL_ERROR
      "Highway ${HWYFFT_HWY_VERSION} or later was not found. Set hwy_DIR or "
      "CMAKE_PREFIX_PATH, or HWYFFT_DOWNLOAD_HIGHWAY=ON.")
  endif()
endif()
if(TARGET hwy AND NOT TARGET hwy::hwy)
  add_library(hwy::hwy ALIAS hwy)
endif()

# ---------------------------------------------------------------------------
# Compiler flags shared by all hwyFFT targets.
add_library(hwyfft_options INTERFACE)
if(MSVC)
  # No FMA contraction: Highway emits FMA explicitly where it is wanted.
  # cl does not contract under /fp:precise (Visual Studio 2022 and later);
  # clang-cl does, so it is told not to. /Zc:__cplusplus for correct feature
  # detection.
  target_compile_options(hwyfft_options INTERFACE /W4 /Zc:__cplusplus)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(hwyfft_options INTERFACE /clang:-ffp-contract=off)
  else()
    target_compile_options(hwyfft_options INTERFACE /fp:precise)
  endif()
  if(HWYFFT_WERROR)
    target_compile_options(hwyfft_options INTERFACE /WX)
  endif()
else()
  target_compile_options(hwyfft_options INTERFACE
    -Wall -Wextra -ffp-contract=off)
  if(HWYFFT_WERROR)
    target_compile_options(hwyfft_options INTERFACE -Werror)
  endif()
endif()
if(WIN32)
  target_compile_definitions(hwyfft_options INTERFACE
    _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

if(HWYFFT_CLANG_TIDY)
  find_program(HWYFFT_CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
  set(CMAKE_CXX_CLANG_TIDY "${HWYFFT_CLANG_TIDY_EXE}")
endif()

add_subdirectory(src)

if(HWYFFT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(HWYFFT_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Installation: the library, its header, a CMake package (find_package(
# hwyfft), target hwyfft::hwyfft) and a pkg-config file (hwyfft.pc).
#
# Several configurations can be installed into one prefix if their libraries
# have different names (CMAKE_DEBUG_POSTFIX, CMAKE_RELWITHDEBINFO_POSTFIX).
if(HWYFFT_INSTALL)
  include(CMakePackageConfigHelpers)
  set(HWYFFT_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/hwyfft")

  install(TARGETS hwyfft EXPORT hwyfftTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(DIRECTORY include/hwyfft
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/hwyfft")
  # Highway built here is part of the installed library, so its license is
  # installed too (an installed Highway package comes with its own).
  get_target_property(_hwy_imported hwy::hwy IMPORTED)
  if(NOT _hwy_imported)
    get_target_property(_hwy_source_dir hwy::hwy SOURCE_DIR)
    install(FILES "${_hwy_source_dir}/LICENSE" RENAME LICENSE-highway
            DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/hwyfft")
  endif()

  # A shared hwyfft contains Highway. A static one needs it at link time:
  # either the installed Highway package it was built against, or the
  # Highway built here, installed as hwyfft_hwy so that it cannot clash
  # with another Highway installation.
  set(HWYFFT_FIND_HWY_PACKAGE FALSE)
  set(HWYFFT_PC_LIBS_PRIVATE "")
  if(NOT BUILD_SHARED_LIBS)
    if(_hwy_imported)
      set(HWYFFT_FIND_HWY_PACKAGE TRUE)
      set(HWYFFT_PC_LIBS_PRIVATE "-lhwy")
    else()
      get_target_property(_hwy_target hwy::hwy ALIASED_TARGET)
      if(NOT _hwy_target)
        set(_hwy_target hwy)
      endif()
      set_target_properties(${_hwy_target} PROPERTIES
        OUTPUT_NAME hwyfft_hwy EXPORT_NAME hwy)
      install(TARGETS ${_hwy_target} EXPORT hwyfftTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
      set(HWYFFT_PC_LIBS_PRIVATE "-lhwyfft_hwy")
    endif()
    if(APPLE)
      string(APPEND HWYFFT_PC_LIBS_PRIVATE " -lc++")
    elseif(NOT MSVC)
      string(APPEND HWYFFT_PC_LIBS_PRIVATE " -lstdc++ -lm -pthread")
    endif()
  endif()

  install(EXPORT hwyfftTargets NAMESPACE hwyfft::
          DESTINATION "${HWYFFT_CMAKE_DIR}")
  configure_package_config_file(cmake/hwyfftConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/hwyfftConfig.cmake"
    INSTALL_DESTINATION "${HWYFFT_CMAKE_DIR}")
  # 0.x: minor versions may be incompatible.
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/hwyfftConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/hwyfftConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/hwyfftConfigVersion.cmake"
          DESTINATION "${HWYFFT_CMAKE_DIR}")
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
  set(HWYFFT_PC_POSTFIX "${CMAKE_${_config}_POSTFIX}")
  configure_file(cmake/hwyfft.pc.in "${CMAKE_CURRENT_BINARY_DIR}/hwyfft.pc"
                 @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/hwyfft.pc"
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

  # The compatibility package, under share/hwyfft/compat: neither compilers
  # nor find_package look there unless told to (FFTW3_DIR), so it cannot be
  # mistaken for FFTW.
  if(HWYFFT_FFTW3_COMPAT)
    set(HWYFFT_COMPAT_DIR "${CMAKE_INSTALL_DATADIR}/hwyfft/compat")
    install(FILES compat/fftw3.h DESTINATION "${HWYFFT_COMPAT_DIR}/include")
    configure_package_config_file(cmake/FFTW3Config.cmake.in
      "${CMAKE_CURRENT_BINARY_DIR}/compat/FFTW3Config.cmake"
      INSTALL_DESTINATION "${HWYFFT_COMPAT_DIR}/cmake"
      PATH_VARS HWYFFT_CMAKE_DIR HWYFFT_COMPAT_DIR)
    # The version of the FFTW3 interface that the header follows.
    write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/compat/FFTW3ConfigVersion.cmake"
      VERSION 3.3 COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/compat/FFTW3Config.cmake"
                  "${CMAKE_CURRENT_BINARY_DIR}/compat/FFTW3ConfigVersion.cmake"
            DESTINATION "${HWYFFT_COMPAT_DIR}/cmake")
  endif()
endif()
