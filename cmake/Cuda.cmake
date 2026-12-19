# CUDA discovery and the host/CUDA build separation (roadmap §14.1, M01-T05).
#
# Host presets set OPENINFER_ENABLE_CUDA=OFF and never require a toolkit.
# When CUDA is requested, CUDAToolkit 13.0+ is REQUIRED. nvcc is never used
# (kernels compile through NVRTC at runtime, ADR-001), so only the toolkit's
# libraries and headers are consumed, through the CUDA::* imported targets.
#
# NCCL is a system/vendor library (§12.2) discovered softly here: it becomes
# REQUIRED only when the multi-GPU runtime actually links it (M12).
if(NOT OPENINFER_ENABLE_CUDA)
  return()
endif()

find_package(CUDAToolkit 13.0 REQUIRED)
message(STATUS "CUDA: toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_LIBRARY_ROOT}")

find_package(NCCL QUIET)
if(NCCL_FOUND)
  message(STATUS "CUDA: NCCL ${NCCL_VERSION} at ${NCCL_LIBRARY}")
else()
  message(STATUS "CUDA: NCCL not found (needed from M12 / the runtime module)")
endif()
