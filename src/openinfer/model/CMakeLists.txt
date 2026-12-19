# model — safetensors and the model bundle (roadmap §10.3).
openinfer_add_module_library(model)
target_link_libraries(openinfer_model PUBLIC openinfer_base openinfer_config)
