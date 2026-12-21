# CUDA discovery. The toolkit is a hard requirement: the CUDA platform
# layer (the cuda module) builds unconditionally — there is no host-only
# build mode. nvcc is never used (kernels compile through NVRTC at
# runtime), so only the toolkit's libraries and headers are consumed,
# through the CUDA::* imported targets.
find_package(CUDAToolkit 13.0 REQUIRED)
message(STATUS "CUDA: toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_LIBRARY_ROOT}")

# NCCL is a system/vendor library, discovered softly here: it becomes
# REQUIRED only when the multi-GPU runtime actually links it. The cuda
# module compiles its NCCL wrappers only when the library is present.
find_package(NCCL QUIET)
if(NCCL_FOUND)
  message(STATUS "CUDA: NCCL ${NCCL_VERSION} at ${NCCL_LIBRARY}")
else()
  message(STATUS "CUDA: NCCL not found (the cuda module builds without its NCCL wrappers)")
endif()
