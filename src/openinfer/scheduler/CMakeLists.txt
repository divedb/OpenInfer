# scheduler — continuous batching (roadmap §10.10).
openinfer_add_module_library(scheduler)
target_link_libraries(openinfer_scheduler PUBLIC openinfer_base openinfer_engine)
