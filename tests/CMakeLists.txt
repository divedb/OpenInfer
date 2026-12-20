# Registers a GoogleTest executable `name`, built from `<name>.cc` in the
# current directory, under the `unit` ctest label. Further arguments
# are linked PRIVATE. The warning profile and the sanitizer flags apply as for
# module targets. Defined before the subdirectories so that they inherit it.
function(openinfer_add_unit_test name)
  add_executable(${name} ${name}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "unit")
endfunction()

# Test tree: unit/gpu/integration/e2e/differential + data.
add_subdirectory(unit)
