cmake_minimum_required(VERSION 3.24)

project(OmniKV LANGUAGES CXX C)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(OMNIKV_BUILD_TESTS "Build OmniKV unit and integration tests" ON)
option(OMNIKV_BUILD_BENCHMARKS "Build OmniKV benchmarks" ON)
option(OMNIKV_BUILD_EXAMPLES "Build OmniKV examples" ON)
option(OMNIKV_WARNINGS_AS_ERRORS "Treat warnings as errors" ON)
option(OMNIKV_WITH_PYTHON "Build Python bindings (nanobind)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# PIC everywhere: the Python SDK links OmniKV static archives into a
# shared nanobind module (executables are unaffected by the flag).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Same GCC <format>/__int128 eager-instantiation defect as in the deps
# superbuild (see cmake/deps/CMakeLists.txt); module scanning is not used.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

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
# gflags' config only creates the namespaced gflags::gflags target when
# GFLAGS_USE_TARGET_NAMESPACE is set (legacy option).
set(GFLAGS_USE_TARGET_NAMESPACE ON)
find_package(gflags REQUIRED)

# bRPC 1.18 installs headers and the static library but no CMake package
# config; construct an imported target with its transitive link
# dependencies (see third_party/brpc/CMakeLists.txt link line).
find_path(BRPC_INCLUDE_DIR NAMES brpc/server.h
          HINTS "${OMNIKV_DEPS_PREFIX}/include" REQUIRED)
find_library(BRPC_LIBRARY NAMES brpc
             HINTS "${OMNIKV_DEPS_PREFIX}/lib" REQUIRED)
if(NOT TARGET brpc::brpc)
  add_library(brpc::brpc UNKNOWN IMPORTED)
  set_target_properties(brpc::brpc PROPERTIES
    IMPORTED_LOCATION "${BRPC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${BRPC_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES
      "protobuf::libprotobuf;gflags::gflags;leveldb;ssl;crypto;z;dl;pthread")
endif()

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

# ---------------------------------------------------------------------------
# Python SDK (nanobind; requirements F11)
# ---------------------------------------------------------------------------
if(OMNIKV_WITH_PYTHON)
  # nanobind's helpers read Python_* variables from the caller's scope,
  # so use find_package(Python) (not Python3) here: same find module,
  # shared targets, and Python_INCLUDE_DIRS resolves for nanobind-static.
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  set(NB_TEST OFF CACHE BOOL "" FORCE)
  set(NB_CREATE_INSTALL_RULES OFF CACHE BOOL "" FORCE)
  add_subdirectory(third_party/nanobind)
  # The strict warning set does not apply to third-party headers compiled
  # into this TU (nanobind is not -Werror clean); our own file is included
  # via the module and kept warning-clean by inspection in CI.
  nanobind_add_module(_omnikv NOMINSIZE LTO src/python/omnikv_python.cc)
  target_link_libraries(_omnikv PRIVATE OmniKV::store Python::Module)
  target_include_directories(_omnikv PRIVATE ${CMAKE_SOURCE_DIR}/include)
  # Stage the importable package under build/python for dev workflows
  # (PYTHONPATH=build/python); wheel packaging is a near-term item.
  add_custom_command(TARGET _omnikv POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/python/omnikv
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_omnikv>
            ${CMAKE_BINARY_DIR}/python/omnikv/
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_SOURCE_DIR}/python/omnikv/__init__.py
            ${CMAKE_BINARY_DIR}/python/omnikv/
    COMMENT "staging omnikv python package"
    VERBATIM)
endif()

if(OMNIKV_BUILD_BENCHMARKS)
  set(BENCHMARK_ENABLE_TESTING OFF)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF)
  add_subdirectory(third_party/benchmark EXCLUDE_FROM_ALL)
  add_executable(omnikv_store_bench benchmarks/store/store_bench.cc)
  target_link_libraries(omnikv_store_bench PRIVATE OmniKV::store OmniKV::rpc
    gflags::gflags)
  target_compile_options(omnikv_store_bench PRIVATE ${OMNIKV_CXX_WARNINGS})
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
