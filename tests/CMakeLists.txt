# Driver initialization alone leaves process-lifetime allocations on WSL.
# Share the CUDA platform suppression across GPU callers. Keep LeakSanitizer
# enabled for project allocations.
file(WRITE "${CMAKE_BINARY_DIR}/cuda_lsan_suppressions.txt" "leak:libcuda.so\n")
function(openinfer_cuda_test_environment)
  if(OPENINFER_SANITIZER STREQUAL "address")
    set_tests_properties(${ARGN} PROPERTIES ENVIRONMENT
      "LSAN_OPTIONS=suppressions=${CMAKE_BINARY_DIR}/cuda_lsan_suppressions.txt")
  endif()
endfunction()

# Registers `<module>_<subject>` from `<subject>.cc` in the
# current directory, under the `unit` ctest label. Further arguments
# are linked PRIVATE. The warning profile and the sanitizer flags apply as for
# module targets. Defined before the subdirectories so that they inherit it.
function(openinfer_add_unit_test subject)
  get_filename_component(module "${CMAKE_CURRENT_SOURCE_DIR}" NAME)
  set(name "${module}_${subject}")
  add_executable(${name} ${subject}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  # Shared test helpers: "support/<file>.h".
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  # A deadlocked test fails after two minutes instead of stalling CI.
  set_tests_properties(${name} PROPERTIES LABELS "unit" TIMEOUT 120)
endfunction()

# Registers `<module>_<subject>` from `<subject>.cc` in the
# current directory, under the `gpu` ctest label: real GPU work that runs
# on GPU machines and the self-hosted CI stages (the host presets select
# unit|differential). Further arguments are linked PRIVATE. The warning
# profile and the sanitizer flags apply as for module targets.
function(openinfer_add_gpu_test subject)
  get_filename_component(module "${CMAKE_CURRENT_SOURCE_DIR}" NAME)
  set(name "${module}_${subject}")
  add_executable(${name} ${subject}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "gpu" TIMEOUT 300)
  openinfer_cuda_test_environment(${name})
endfunction()

# Registers a GoogleTest executable `name`, built from `<name>.cc` in the
# current directory, under the `differential` ctest label. The test reads the
# reference's golden fixtures from OPENINFER_GOLDEN_DIR and the pinned Qwen
# fixtures from OPENINFER_QWEN_DIR. Further arguments are linked PRIVATE.
function(openinfer_add_differential_test name)
  add_executable(${name} ${name}.cc)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_compile_definitions(${name} PRIVATE
                             OPENINFER_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden"
                             OPENINFER_QWEN_DIR="${PROJECT_SOURCE_DIR}/tests/qwen"
                             OPENINFER_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
  openinfer_target_warnings(${name})
  openinfer_target_sanitizers(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "differential" TIMEOUT 120)
endfunction()

# Test tree: unit/gpu/integration/e2e/differential + data.
add_subdirectory(unit)
add_subdirectory(gpu)
add_subdirectory(differential)
