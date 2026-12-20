openinfer_add_unit_test(safetensors_test openinfer_model)
openinfer_add_unit_test(model_bundle_test openinfer_model
                        nlohmann_json::nlohmann_json absl::log_sink
                        absl::log_sink_registry)
# The reference's mock bundles, copied into tests/data.
target_compile_definitions(model_model_bundle_test PRIVATE
                           OPENINFER_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
# Runs apps/tensor_layout against the reference tool's recorded output.
openinfer_add_unit_test(tensor_layout_test absl::strings)
add_dependencies(model_tensor_layout_test tensor_layout)
target_compile_definitions(model_tensor_layout_test PRIVATE
                           OPENINFER_TENSOR_LAYOUT="$<TARGET_FILE:tensor_layout>"
                           OPENINFER_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
