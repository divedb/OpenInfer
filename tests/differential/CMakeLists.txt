# Tests that replay the reference's golden fixtures (tests/golden).
openinfer_add_differential_test(base_bfloat16_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(base_chacha_rng_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(base_env_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(config_model_config_golden_test openinfer_config
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(config_qwen_config_golden_test openinfer_config
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(model_bundle_golden_test openinfer_model
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(model_qwen_weights_golden_test openinfer_model
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(config_topology_golden_test openinfer_config
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(engine_kv_page_manager_golden_test
                                openinfer_engine nlohmann_json::nlohmann_json)
openinfer_add_differential_test(engine_kv_geometry_golden_test
                                openinfer_config openinfer_engine
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(engine_qwen_geometry_golden_test
                                openinfer_config openinfer_engine
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(engine_rope_golden_test
                                openinfer_config openinfer_engine
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(tokenizer_hf_golden_test openinfer_tokenizer openinfer_chat
                                absl::flat_hash_map
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(chat_renders_golden_test openinfer_chat
                                absl::flat_hash_map
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(chat_prompt_parse_golden_test openinfer_chat)
openinfer_add_differential_test(batch_trace_test openinfer_scheduler
                                openinfer_engine
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(serving_schema_sse_golden_test
                                openinfer_serving openinfer_chat
                                nlohmann_json::nlohmann_json)
if(OPENINFER_SANITIZER STREQUAL "thread")
  # TSAN instruments every step of the full vocabulary replay.
  set_tests_properties(tokenizer_hf_golden_test PROPERTIES TIMEOUT 300)
endif()

# The committed fixtures allow replay on hosts without the Rust reference.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(OPENINFER_HTTP_REFERENCE "" CACHE FILEPATH "Optional live Rust http-reference binary")
set(http_reference_args)
if(OPENINFER_HTTP_REFERENCE)
  list(APPEND http_reference_args --reference "${OPENINFER_HTTP_REFERENCE}")
endif()
add_test(NAME http_diff_test COMMAND "${Python3_EXECUTABLE}"
         "${CMAKE_CURRENT_SOURCE_DIR}/http_diff_test.py"
         --server $<TARGET_FILE:openinfer_server> ${http_reference_args})
set_tests_properties(http_diff_test PROPERTIES TIMEOUT 120 LABELS "differential")
add_test(NAME paired_http_test COMMAND "${Python3_EXECUTABLE}" -B
         "${CMAKE_CURRENT_SOURCE_DIR}/paired_http_test.py"
         --server $<TARGET_FILE:openinfer_server> --router $<TARGET_FILE:openinfer_server_router>)
set_tests_properties(paired_http_test PROPERTIES TIMEOUT 90 LABELS "differential")
add_test(NAME server_shutdown_test COMMAND "${Python3_EXECUTABLE}" -B
         "${CMAKE_CURRENT_SOURCE_DIR}/server_shutdown_test.py"
         --server $<TARGET_FILE:openinfer_server>)
set_tests_properties(server_shutdown_test PROPERTIES TIMEOUT 60 LABELS "integration;differential")
