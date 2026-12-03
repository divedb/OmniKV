# OmniKV source tree: one library per module (see docs/architecture.md §2).

# --- omnikv_core: error/status types, configuration, utilities -----------
add_library(omnikv_core
  core/status.cc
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
# Proto path mirrors the package (omnikv.master.v1) so generated headers
# are included as "omnikv/master/v1/master.pb.h".
set(OMNIKV_PROTO ${CMAKE_CURRENT_SOURCE_DIR}/proto/omnikv/master/v1/master.proto)
set(OMNIKV_PROTO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/proto)
set(OMNIKV_PROTO_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/proto_gen)
file(MAKE_DIRECTORY ${OMNIKV_PROTO_GEN_DIR})

add_custom_command(
  OUTPUT ${OMNIKV_PROTO_GEN_DIR}/omnikv/master/v1/master.pb.cc
         ${OMNIKV_PROTO_GEN_DIR}/omnikv/master/v1/master.pb.h
  COMMAND protobuf::protoc
          --proto_path=${OMNIKV_PROTO_ROOT}
          --cpp_out=${OMNIKV_PROTO_GEN_DIR}
          ${OMNIKV_PROTO}
  DEPENDS ${OMNIKV_PROTO}
  COMMENT "protoc omnikv/master/v1/master.proto"
  VERBATIM)

add_library(omnikv_proto
  ${OMNIKV_PROTO_GEN_DIR}/omnikv/master/v1/master.pb.cc
)
add_library(OmniKV::proto ALIAS omnikv_proto)
target_include_directories(omnikv_proto PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${OMNIKV_PROTO_GEN_DIR}
)
target_link_libraries(omnikv_proto PUBLIC
  protobuf::libprotobuf
)

# --- omnikv_meta: master core (metadata, registry, allocator, leases) ----
add_library(omnikv_meta
  meta/segment_allocator.cc
  meta/metadata_store.cc
  meta/worker_registry.cc
  meta/master_service.cc
)
add_library(OmniKV::meta ALIAS omnikv_meta)
target_link_libraries(omnikv_meta PUBLIC
  OmniKV::core
  OmniKV::proto
  absl::synchronization
  absl::flat_hash_map
  absl::hash
  absl::random_random
)

# --- omnikv_transfer: data-plane wire codec + segment validation ----------
# (connection/reactor layers are added in the next increment)
add_library(omnikv_transfer
  transfer/wire.cc
  transfer/segment_table.cc
  transfer/net.cc
  transfer/data_plane.cc
  transfer/transfer_engine.cc
)
add_library(OmniKV::transfer ALIAS omnikv_transfer)
target_link_libraries(omnikv_transfer PUBLIC
  OmniKV::core
  absl::strings
)

# --- omnikv_client: typed bRPC master client --------------------------------
add_library(omnikv_client
  client/master_client.cc
)
add_library(OmniKV::client ALIAS omnikv_client)
target_link_libraries(omnikv_client PUBLIC
  OmniKV::proto
  brpc::brpc
  gflags::gflags
)

# --- omnikv_rpc: bRPC adapter over the master core ------------------------
add_library(omnikv_rpc
  rpc/master_rpc.cc
  rpc/metrics_http.cc
)
add_library(OmniKV::rpc ALIAS omnikv_rpc)
target_link_libraries(omnikv_rpc PUBLIC
  OmniKV::meta
  brpc::brpc
  gflags::gflags
)

# --- omnikv_store: client SDK (control + data plane orchestration) ---------
add_library(omnikv_store
  store/store.cc
)
add_library(OmniKV::store ALIAS omnikv_store)
target_link_libraries(omnikv_store PUBLIC
  OmniKV::client
  OmniKV::transfer
  OmniKV::core
)

# --- executables ------------------------------------------------------------
add_executable(omnikv_master
  worker/master_main.cc
)
target_link_libraries(omnikv_master PRIVATE
  OmniKV::rpc
)

add_executable(omnikv_worker
  worker/worker_main.cc
)
target_link_libraries(omnikv_worker PRIVATE
  OmniKV::store
)
# Target-scoped warnings for OmniKV-owned code only (not third_party).
foreach(target omnikv_core omnikv_proto omnikv_transfer omnikv_client omnikv_meta omnikv_rpc omnikv_store omnikv_master omnikv_worker)
  target_compile_options(${target} PRIVATE ${OMNIKV_CXX_WARNINGS})
  target_compile_definitions(${target} PRIVATE
    $<$<CONFIG:Release>:NDEBUG>)
endforeach()
