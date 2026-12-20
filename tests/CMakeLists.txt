# Registers `<module>_<subject>` from `<subject>.cc` in the
# current directory, under the `unit` ctest label. Further arguments
# are linked PRIVATE. The warning profile and the sanitizer flags apply as for
# module targets. Defined before the subdirectories so that they inherit it.
function(openinfer_add_unit_test subject)
  get_filename_component(module "${CMAKE_CURRENT_SOURCE_DIR}" NAME)
  set(name "${module}_${subject}")
  add_executable(${name} ${subject}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  # A deadlocked test fails after two minutes instead of stalling CI.
  set_tests_properties(${name} PROPERTIES LABELS "unit" TIMEOUT 120)
endfunction()

# Registers a GoogleTest executable `name`, built from `<name>.cc` in the
# current directory, under the `differential` ctest label. The test reads the
# golden fixtures from the directory in OPENINFER_GOLDEN_DIR. Further arguments
# are linked PRIVATE.
function(openinfer_add_differential_test name)
  add_executable(${name} ${name}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  target_compile_definitions(${name} PRIVATE
                             OPENINFER_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "differential" TIMEOUT 120)
endfunction()

# Test tree: unit/gpu/integration/e2e/differential + data.
add_subdirectory(unit)
add_subdirectory(differential)
