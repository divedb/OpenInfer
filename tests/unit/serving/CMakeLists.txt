# The serving tests drive the SSE wire format and the response schema; the
# golden replays live in tests/differential.
openinfer_add_unit_test(sse_test openinfer_serving
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(schema_test openinfer_serving
                        nlohmann_json::nlohmann_json)
# The handler test runs the full HTTP stack over the mock bundle's
# tokenizer with a fake executor.
openinfer_add_unit_test(inference_handler_test openinfer_serving
                        openinfer_engine openinfer::coro_http)
target_compile_definitions(serving_inference_handler_test PRIVATE
                           OPENINFER_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(OPENINFER_SANITIZER STREQUAL "thread")
  # coro_http's coroutine runtime reports races in its own shutdown path;
  # the serving spike re-evaluates.
  target_compile_definitions(serving_inference_handler_test PRIVATE
                             OPENINFER_TSAN=1)
endif()
