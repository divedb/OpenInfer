# runtime — GPU runtime, layers, pipeline, executor (roadmap §10.9); gated.
if(NOT INFIRE_ENABLE_CUDA)
  return()
endif()

infire_add_module_library(runtime)
target_link_libraries(infire_runtime
                      PUBLIC infire_base infire_config infire_model infire_engine
                             infire_cuda infire_kernels)
