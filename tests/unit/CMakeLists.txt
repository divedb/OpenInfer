# Smoke test: a plain main until GoogleTest arrives with the third-party
# milestone. It links every host module so the skeleton graph is exercised
# end to end.
add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test
                      PRIVATE openinfer_base openinfer_config openinfer_model
                              openinfer_tokenizer openinfer_chat openinfer_engine
                              openinfer_scheduler openinfer_serving)
openinfer_target_warnings(smoke_test)
openinfer_target_sanitizers(smoke_test)
add_test(NAME smoke_test COMMAND smoke_test)
set_tests_properties(smoke_test PROPERTIES LABELS "unit")

# Third-party smoke: one use of each approved dependency.
add_executable(third_party_smoke_test third_party_smoke_test.cc)
target_link_libraries(third_party_smoke_test
                      PRIVATE GTest::gtest_main
                              absl::status absl::statusor absl::strings
                              nlohmann_json::nlohmann_json
                              CLI11::CLI11
                              openinfer::minja
                              openinfer::coro_http)
openinfer_target_warnings(third_party_smoke_test)
openinfer_target_sanitizers(third_party_smoke_test)
if(OPENINFER_SANITIZER STREQUAL "thread")
  # The TSAN scope is our own concurrency code; yalantinglibs' coroutine
  # runtime reports races in its own shutdown path. The serving spike
  # re-evaluates.
  target_compile_definitions(third_party_smoke_test PRIVATE OPENINFER_TSAN=1)
endif()
add_test(NAME third_party_smoke_test COMMAND third_party_smoke_test)
set_tests_properties(third_party_smoke_test PROPERTIES LABELS "unit")

# Module test directories (tests/unit/<module>/...), registered through
# openinfer_add_unit_test().
add_subdirectory(base)
add_subdirectory(config)
add_subdirectory(model)
add_subdirectory(tokenizer)
add_subdirectory(chat)
add_subdirectory(engine)
add_subdirectory(disagg)
add_subdirectory(cuda)
add_subdirectory(runtime)
add_subdirectory(kernels)
add_subdirectory(scheduler)
add_subdirectory(serving)
