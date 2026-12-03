# OmniKV dependency superbuild.
#
# Builds and installs pinned third_party/ dependencies into a single prefix
# (default: <build>/deps-prefix) so the main OmniKV build can consume them
# via find_package(). Driven by scripts/build_deps.sh.
#
# Order: abseil -> protobuf -> brpc (brpc find_package's the first two at
# configure time). googletest/benchmark are built as part of the main
# project instead (no install needed).

cmake_minimum_required(VERSION 3.24)
project(OmniKVDeps LANGUAGES CXX C)

include(ExternalProject)

set(OMNIKV_DEPS_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/deps-prefix"
    CACHE PATH "Install prefix for OmniKV dependencies")

set(common_cmake_args
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${OMNIKV_DEPS_PREFIX}
    -DCMAKE_PREFIX_PATH=${OMNIKV_DEPS_PREFIX}
    -DBUILD_SHARED_LIBS=OFF
    # PIC is required: the Python SDK links these static archives into
    # a shared module (protobuf's TLS relocs fail otherwise).
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DCMAKE_CXX_STANDARD=20
    -DCMAKE_CXX_STANDARD_REQUIRED=ON
    # GCC 13/14 + CMake module scanning eagerly instantiates libstdc++'s
    # buggy formatter<__int128> (known <format>/<chrono_io> defect); module
    # scanning is not needed for brpc/protobuf.
    -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
)

find_program(CCACHE_FOUND ccache)
if(CCACHE_FOUND)
  list(APPEND common_cmake_args
       -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
       -DCMAKE_C_COMPILER_LAUNCHER=ccache)
endif()

ExternalProject_Add(abseil
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/abseil
  CMAKE_ARGS ${common_cmake_args}
    -DABSL_ENABLE_INSTALL=ON
    -DABSL_PROPAGATE_CXX_STD=ON
    -DABSL_BUILD_TESTING=OFF
  BUILD_COMMAND ${CMAKE_COMMAND} --build . --parallel
  INSTALL_COMMAND ${CMAKE_COMMAND} --install .
)

ExternalProject_Add(protobuf
  DEPENDS abseil
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/protobuf
  CMAKE_ARGS ${common_cmake_args}
    -Dprotobuf_BUILD_TESTS=OFF
    -Dprotobuf_BUILD_PROTOBUF_BINARIES=ON
    -Dprotobuf_BUILD_LIBPROTOC=ON
    -Dprotobuf_INSTALL=ON
    -Dprotobuf_ABSL_PROVIDER=package
  BUILD_COMMAND ${CMAKE_COMMAND} --build . --parallel
  # Post-install: merge utf8_range.a into libprotobuf.a. protobuf >= 25
  # splits UTF-8 validation symbols into a separate library; consumers
  # that locate protobuf via CMake's MODULE-mode FindProtobuf (bRPC does)
  # only link "libprotobuf" and fail with undefined utf8_range_* symbols.
  # Merging makes the prefix self-contained for both config- and
  # module-mode consumers.
  INSTALL_COMMAND ${CMAKE_COMMAND} --install .
    COMMAND sh -c "cd ${OMNIKV_DEPS_PREFIX}/lib && ar x libutf8_range.a && ar r libprotobuf.a utf8_range.c.o && ranlib libprotobuf.a && rm -f utf8_range.c.o"
)

# brpc: links system gflags/openssl/zlib; finds protobuf+absl in the
# deps prefix. Tools and optional deps are disabled to keep the tree lean.
#
# PATCH (documented, applied at build time, submodule kept pristine):
# brpc's CMakeLists unconditionally defines __STRICT_ANSI__ while compiling
# with -std=gnu++20. That combination disables GNU extensions in libstdc++
# headers and, together with <chrono>/<format> (pulled by protobuf/glog
# headers), trips a libstdc++ 13/14 defect: eager instantiation of
# std::formatter<__int128, wchar_t> (ambiguous partial specializations).
# Verified: the same TU compiles cleanly once __STRICT_ANSI__ is removed
# (see docs/research/environment.md history and git log).
#
# WITH_GLOG=OFF: system glog on Ubuntu 24.04 is 0.6 which predates C++20
# <chrono> fixes; brpc uses its builtin butil logging instead and OmniKV
# uses absl::Log (docs/architecture.md §7) — one fewer system dependency.
ExternalProject_Add(brpc
  DEPENDS protobuf
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/brpc
  PATCH_COMMAND sed -i
    -e "/^[[:space:]]*__STRICT_ANSI__[[:space:]]*$/d"
    ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/brpc/CMakeLists.txt
  CMAKE_ARGS ${common_cmake_args}
    -DWITH_GLOG=OFF
    -DWITH_DEBUG_SYMBOLS=OFF
    -DBUILD_BRPC_TOOLS=OFF
    -DBUILD_UNIT_TESTS=OFF
    -DBUILD_FUZZ_TESTS=OFF
    -DDOWNLOAD_GTEST=OFF
    -DWITH_THRIFT=OFF
    -DWITH_SNAPPY=OFF
    -DWITH_MESALINK=OFF
  BUILD_COMMAND ${CMAKE_COMMAND} --build . --parallel
  INSTALL_COMMAND ${CMAKE_COMMAND} --install .
)

message(STATUS "OmniKV deps will install to: ${OMNIKV_DEPS_PREFIX}")
