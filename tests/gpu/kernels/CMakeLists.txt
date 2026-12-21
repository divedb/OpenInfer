# GPU kernel tests: the shared operator suite and the NVRTC dispatch.
openinfer_add_gpu_test(shared_ops_test openinfer_runtime)
openinfer_add_gpu_test(kernel_compiler_test openinfer_runtime)
openinfer_add_gpu_test(matmul_test openinfer_runtime)
