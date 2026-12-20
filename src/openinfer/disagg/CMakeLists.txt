# disagg — disaggregated prefill/decode, OPENINFER_ENABLE_DISAGG.
if(NOT OPENINFER_ENABLE_DISAGG)
  return()
endif()

openinfer_add_module_library(disagg)
target_link_libraries(openinfer_disagg PUBLIC openinfer_serving openinfer_scheduler openinfer_runtime)
