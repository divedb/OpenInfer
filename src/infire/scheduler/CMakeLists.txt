# scheduler — continuous batching (roadmap §10.10).
infire_add_module_library(scheduler)
target_link_libraries(infire_scheduler PUBLIC infire_base infire_engine)
