cmake_minimum_required(VERSION 3.24)

project(OmniKV LANGUAGES CXX C)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(OMNIKV_BUILD_TESTS "Build OmniKV unit and integration tests" ON)
option(OMNIKV_BUILD_BENCHMARKS "Build OmniKV benchmarks" ON)
option(OMNIKV_BUILD_EXAMPLES "Build OmniKV examples" ON)
option(OMNIKV_WARNINGS_AS_ERRORS "Treat warnings as errors" ON)
option(OMNIKV_WITH_PYTHON "Build Python bindings (pybind11)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Dependencies (built by cmake/deps superbuild into OMNIKV_DEPS_PREFIX)
# ---------------------------------------------------------------------------
set(OMNIKV_DEPS_PREFIX "${CMAKE_BINARY_DIR}/deps-prefix" CACHE PATH
    "Prefix where OmniKV dependencies are installed (see scripts/build_deps.sh)")
list(APPEND CMAKE_PREFIX_PATH "${OMNIKV_DEPS_PREFIX}")

find_package(absl CONFIG REQUIRED)
find_package(Protobuf CONFIG REQUIRED)  # protobuf::libprotobuf, protobuf::protoc
find_package(brpc CONFIG REQUIRED)
find_package(gflags REQUIRED)
find_package(glog 0.6 REQUIRED glog::glog)

# ---------------------------------------------------------------------------
# Compiler warnings (GCC/Clang, C++)
# ---------------------------------------------------------------------------
set(OMNIKV_CXX_WARNINGS
    -Wall
    -Wextra
    -Wshadow
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Wcast-align
    -Woverloaded-virtual
    -Wpedantic
    -Wconversion
    -Wsign-conversion
    -Wdouble-promotion)
if(OMNIKV_WARNINGS_AS_ERRORS)
  list(APPEND OMNIKV_CXX_WARNINGS -Werror)
endif()

find_program(CCACHE_FOUND ccache)
if(CCACHE_FOUND)
  set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
  set(CMAKE_C_COMPILER_LAUNCHER ccache)
endif()

# ---------------------------------------------------------------------------
# OmniKV libraries
# ---------------------------------------------------------------------------
add_subdirectory(src)

# ---------------------------------------------------------------------------
# Tests and benchmarks
# ---------------------------------------------------------------------------
if(OMNIKV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(third_party/googletest EXCLUDE_FROM_ALL)
  add_subdirectory(tests)
endif()

if(OMNIKV_BUILD_BENCHMARKS)
  set(BENCHMARK_ENABLE_TESTING OFF)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF)
  add_subdirectory(third_party/benchmark EXCLUDE_FROM_ALL)
endif()

# ---------------------------------------------------------------------------
# Developer conveniences
# ---------------------------------------------------------------------------
find_program(CLANG_FORMAT_BIN NAMES clang-format clang-format-18)
if(CLANG_FORMAT_BIN)
  file(GLOB_RECURSE OMNIKV_FORMAT_SOURCES
       CONFIGURE_DEPENDS
       "${CMAKE_SOURCE_DIR}/src/*.cc"
       "${CMAKE_SOURCE_DIR}/src/*.h"
       "${CMAKE_SOURCE_DIR}/src/*.proto"
       "${CMAKE_SOURCE_DIR}/include/*.h"
       "${CMAKE_SOURCE_DIR}/tests/*.cc")
  add_custom_target(omnikv-format
    COMMAND ${CLANG_FORMAT_BIN} -i --style=file ${OMNIKV_FORMAT_SOURCES}
    COMMENT "clang-format all OmniKV sources"
    VERBATIM)
endif()

message(STATUS "OmniKV configuration:")
message(STATUS "  build type      : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ standard    : ${CMAKE_CXX_STANDARD}")
message(STATUS "  deps prefix     : ${OMNIKV_DEPS_PREFIX}")
message(STATUS "  tests           : ${OMNIKV_BUILD_TESTS}")
message(STATUS "  python bindings : ${OMNIKV_WITH_PYTHON}")
