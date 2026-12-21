# kernels — CUDA sources, compilation, launchers, the frozen host/device
# ABI structs and the peer-collective runtime gate.
openinfer_add_module_library(kernels peer_allreduce.cc)
target_link_libraries(openinfer_kernels PUBLIC openinfer_base openinfer_cuda)
