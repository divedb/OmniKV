# OmniKV tests. Unit tests link module libraries directly; integration
# tests spawn real master/worker processes.

add_executable(omnikv_unit_tests
  unit/status_test.cc
  unit/segment_allocator_test.cc
  unit/metadata_store_test.cc
  unit/master_service_test.cc
  unit/wire_test.cc
)
target_link_libraries(omnikv_unit_tests PRIVATE
  OmniKV::core
  OmniKV::meta
  OmniKV::transfer
  GTest::gtest_main
)
target_compile_options(omnikv_unit_tests PRIVATE ${OMNIKV_CXX_WARNINGS})

add_executable(omnikv_integration_tests
  integration/master_rpc_test.cc
  integration/data_plane_test.cc
  integration/end_to_end_test.cc
)
target_link_libraries(omnikv_integration_tests PRIVATE
  OmniKV::rpc
  OmniKV::store
  GTest::gtest_main
)
target_compile_options(omnikv_integration_tests PRIVATE ${OMNIKV_CXX_WARNINGS})

include(GoogleTest)
gtest_discover_tests(omnikv_unit_tests)
gtest_discover_tests(omnikv_integration_tests)
