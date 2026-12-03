# OmniKV source tree: one library per module (see docs/architecture.md §2).

# --- omnikv_core: error/status types, configuration, utilities -----------
add_library(omnikv_core
  src/core/status.cc
)
add_library(OmniKV::core ALIAS omnikv_core)
target_include_directories(omnikv_core PUBLIC
  ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(omnikv_core PUBLIC
  absl::status
  absl::str_format
)

# --- omnikv_proto: generated protobuf sources -----------------------------
set(OMNIKV_PROTO ${CMAKE_CURRENT_SOURCE_DIR}/proto/omnikv.proto)
set(OMNIKV_PROTO_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/proto_gen)
file(MAKE_DIRECTORY ${OMNIKV_PROTO_GEN_DIR})

add_custom_command(
  OUTPUT ${OMNIKV_PROTO_GEN_DIR}/omnikv.pb.cc
         ${OMNIKV_PROTO_GEN_DIR}/omnikv.pb.h
  COMMAND protobuf::protoc
          --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto
          --cpp_out=${OMNIKV_PROTO_GEN_DIR}
          ${OMNIKV_PROTO}
  DEPENDS ${OMNIKV_PROTO}
  COMMENT "protoc omnikv.proto"
  VERBATIM)

add_library(omnikv_proto
  ${OMNIKV_PROTO_GEN_DIR}/omnikv.pb.cc
)
add_library(OmniKV::proto ALIAS omnikv_proto)
target_include_directories(omnikv_proto PUBLIC
  ${OMNIKV_PROTO_GEN_DIR}
)
target_link_libraries(omnikv_proto PUBLIC
  protobuf::libprotobuf
)

# Target-scoped warnings for OmniKV-owned code only (not third_party).
foreach(target omnikv_core omnikv_proto)
  target_compile_options(${target} PRIVATE ${OMNIKV_CXX_WARNINGS})
  target_compile_definitions(${target} PRIVATE
    $<$<CONFIG:Release>:NDEBUG>)
endforeach()
