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
                                GTest::gmock openinfer_engine
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(serving_schema_sse_golden_test
                                openinfer_serving openinfer_chat
                                nlohmann_json::nlohmann_json)
if(OPENINFER_SANITIZER STREQUAL "thread")
  # TSAN instruments every step of the full vocabulary replay.
  set_tests_properties(tokenizer_hf_golden_test PROPERTIES TIMEOUT 300)
endif()
