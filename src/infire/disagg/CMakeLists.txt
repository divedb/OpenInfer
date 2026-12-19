# disagg — disaggregated prefill/decode (roadmap §10.12), INFIRE_ENABLE_DISAGG.
if(NOT INFIRE_ENABLE_DISAGG)
  return()
endif()

infire_add_module_library(disagg)
target_link_libraries(infire_disagg PUBLIC infire_serving infire_scheduler infire_runtime)
