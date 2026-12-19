# model — safetensors and the model bundle (roadmap §10.3).
infire_add_module_library(model)
target_link_libraries(infire_model PUBLIC infire_base infire_config)
