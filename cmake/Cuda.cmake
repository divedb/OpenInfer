# CUDA discovery and the host/CUDA build separation.
#
# Host presets set OPENINFER_ENABLE_CUDA=OFF and never require a toolkit.
# When CUDA is requested, CUDAToolkit 13.0+ is REQUIRED. nvcc is never used
# (kernels compile through NVRTC at runtime), so only the toolkit's
# libraries and headers are consumed, through the CUDA::* imported targets.
#
# NCCL is a system/vendor library, discovered softly here: it becomes
# REQUIRED only when the multi-GPU runtime actually links it.
if(NOT OPENINFER_ENABLE_CUDA)
  return()
endif()

find_package(CUDAToolkit 13.0 REQUIRED)
message(STATUS "CUDA: toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_LIBRARY_ROOT}")

find_package(NCCL QUIET)
if(NCCL_FOUND)
  message(STATUS "CUDA: NCCL ${NCCL_VERSION} at ${NCCL_LIBRARY}")
else()
  message(STATUS "CUDA: NCCL not found (needed by the runtime module)")
endif()
