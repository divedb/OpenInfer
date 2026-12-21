openinfer_add_unit_test(protocol_test openinfer_disagg
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(kv_transfer_test openinfer_disagg)
target_compile_definitions(disagg_kv_transfer_test PRIVATE OPENINFER_QWEN_DIR="${PROJECT_SOURCE_DIR}/tests/qwen")
