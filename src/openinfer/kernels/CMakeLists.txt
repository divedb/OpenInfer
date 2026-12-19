# kernels — CUDA sources, compilation, launchers (roadmap §10.8); gated.
if(NOT OPENINFER_ENABLE_CUDA)
  return()
endif()

openinfer_add_module_library(kernels)
target_link_libraries(openinfer_kernels PUBLIC openinfer_base openinfer_cuda)
