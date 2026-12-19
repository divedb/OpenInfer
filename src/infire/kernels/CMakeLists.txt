# kernels — CUDA sources, compilation, launchers (roadmap §10.8); gated.
if(NOT INFIRE_ENABLE_CUDA)
  return()
endif()

infire_add_module_library(kernels)
target_link_libraries(infire_kernels PUBLIC infire_base infire_cuda)
