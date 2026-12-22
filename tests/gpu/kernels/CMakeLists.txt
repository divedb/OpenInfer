# GPU kernel tests: the shared operator suite and the NVRTC dispatch.
openinfer_add_gpu_test(shared_ops_test openinfer_runtime)
openinfer_add_gpu_test(kernel_compiler_test openinfer_runtime)
openinfer_add_gpu_test(matmul_test openinfer_runtime)
target_compile_definitions(kernels_kernel_compiler_test PRIVATE
    OPENINFER_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
openinfer_add_gpu_test(sm80_ops_test openinfer_runtime)
openinfer_add_gpu_test(hopper_test openinfer_runtime)
target_compile_definitions(kernels_hopper_test PRIVATE
    OPENINFER_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
openinfer_add_gpu_test(qwen_ops_test openinfer_runtime)
target_compile_definitions(kernels_qwen_ops_test PRIVATE
    OPENINFER_QWEN_DIR="${PROJECT_SOURCE_DIR}/tests/qwen")
set_property(TEST kernels_sm80_ops_test kernels_shared_ops_test kernels_matmul_test
    kernels_kernel_compiler_test kernels_qwen_ops_test APPEND PROPERTY LABELS gpu_sm80)
set_property(TEST kernels_hopper_test kernels_shared_ops_test kernels_matmul_test
    kernels_kernel_compiler_test kernels_qwen_ops_test APPEND PROPERTY LABELS gpu_sm90a)
