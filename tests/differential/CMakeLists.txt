# Tests that replay the reference's golden fixtures (tests/golden).
openinfer_add_differential_test(base_bfloat16_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(base_chacha_rng_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
openinfer_add_differential_test(base_env_golden_test openinfer_base
                                nlohmann_json::nlohmann_json)
