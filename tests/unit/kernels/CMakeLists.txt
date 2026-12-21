# Kernel-layer unit tests: the device ABI probe compiles its kernel
# through NVRTC and skips without a device.
openinfer_add_unit_test(device_abi_test openinfer_kernels)
