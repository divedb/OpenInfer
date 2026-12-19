# engine — CUDA-free engine API and host-side engine logic (roadmap §10.6).
infire_add_module_library(engine)
target_link_libraries(infire_engine PUBLIC infire_base infire_config)
