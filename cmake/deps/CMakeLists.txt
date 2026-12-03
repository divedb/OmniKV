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
    -DCMAKE_CXX_STANDARD=20
    -DCMAKE_CXX_STANDARD_REQUIRED=ON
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
  INSTALL_COMMAND ${CMAKE_COMMAND} --install .
)

# brpc: links system gflags/glog/openssl/zlib; finds protobuf+absl in the
# deps prefix. Tools and optional deps are disabled to keep the tree lean.
ExternalProject_Add(brpc
  DEPENDS protobuf
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/brpc
  CMAKE_ARGS ${common_cmake_args}
    -DWITH_GLOG=ON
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
