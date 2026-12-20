# engine — CUDA-free engine API and host-side engine logic.
openinfer_add_module_library(engine)
target_link_libraries(openinfer_engine PUBLIC openinfer_base openinfer_config)
