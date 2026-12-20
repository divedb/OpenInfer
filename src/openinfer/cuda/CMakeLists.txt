# cuda — CUDA platform RAII layer; gated on the toolkit.
if(NOT OPENINFER_ENABLE_CUDA)
  return()
endif()

openinfer_add_module_library(cuda)
target_link_libraries(openinfer_cuda PUBLIC openinfer_base)
