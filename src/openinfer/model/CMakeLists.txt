# model — safetensors and the model bundle.
openinfer_add_module_library(model dtype.cc model_bundle.cc safetensors.cc
                             tensor.cc weight_manifest.cc)
target_link_libraries(openinfer_model PUBLIC openinfer_base openinfer_config
                                             absl::flat_hash_map
                      PRIVATE nlohmann_json::nlohmann_json)
