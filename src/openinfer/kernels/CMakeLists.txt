# kernels — CUDA sources, compilation, launchers.
openinfer_add_module_library(kernels)
target_link_libraries(openinfer_kernels PUBLIC openinfer_base openinfer_cuda)
