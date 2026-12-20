# model — safetensors and the model bundle.
openinfer_add_module_library(model)
target_link_libraries(openinfer_model PUBLIC openinfer_base openinfer_config)
