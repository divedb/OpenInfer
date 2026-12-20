# scheduler — continuous batching.
openinfer_add_module_library(scheduler)
target_link_libraries(openinfer_scheduler PUBLIC openinfer_base openinfer_engine)
