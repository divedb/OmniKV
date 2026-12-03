# OmniKV tests. Unit tests link module libraries directly; integration
# tests spawn real master/worker processes.

add_executable(omnikv_unit_tests
  unit/status_test.cc
)
target_link_libraries(omnikv_unit_tests PRIVATE
  OmniKV::core
  GTest::gtest_main
)
target_compile_options(omnikv_unit_tests PRIVATE ${OMNIKV_CXX_WARNINGS})

include(GoogleTest)
gtest_discover_tests(omnikv_unit_tests)
