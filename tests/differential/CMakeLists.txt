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
