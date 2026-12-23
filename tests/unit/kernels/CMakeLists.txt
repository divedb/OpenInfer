# Kernel-layer unit tests: the device ABI probe compiles its kernel
# through NVRTC and skips without a device.
openinfer_add_unit_test(device_abi_test openinfer_kernels)
target_compile_definitions(kernels_device_abi_test PRIVATE
  OPENINFER_INFERENCE_CU="${PROJECT_SOURCE_DIR}/infire/infire/src/cuda/kernels/inference.cu")
openinfer_cuda_test_environment(kernels_device_abi_test)
