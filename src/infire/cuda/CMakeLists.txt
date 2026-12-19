# cuda — CUDA platform RAII layer (roadmap §10.7); gated on the toolkit.
if(NOT INFIRE_ENABLE_CUDA)
  return()
endif()

infire_add_module_library(cuda)
target_link_libraries(infire_cuda PUBLIC infire_base)
