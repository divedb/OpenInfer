# cuda — the CUDA platform layer over the driver API: devices, contexts,
# streams, events, memory (pool, VMM, multicast, page-locked), NVRTC
# programs, modules and kernel launches, tensor maps, CUDA graphs,
# cuBLASLt, NCCL and NVTX.
openinfer_add_module_library(cuda cublas_lt.cc device.cc kernel_call.cc
                             module.cc program.cc)
target_link_libraries(openinfer_cuda
                      PUBLIC openinfer_base CUDA::cuda_driver CUDA::cudart
                             CUDA::nvrtc CUDA::cublasLt absl::flat_hash_map)
# The toolkit's headers reach every consumer as system includes, so
# warnings stay off for cuda.h, nvrtc.h, cublasLt.h and friends.
target_include_directories(openinfer_cuda SYSTEM PUBLIC
                           ${CUDAToolkit_INCLUDE_DIRS})
# Default NVRTC include directories for runtime kernel compilation: the
# toolkit's headers and CCCL. Entries are ':'-separated.
target_compile_definitions(openinfer_cuda PUBLIC
    OPENINFER_NVRTC_DEFAULT_INCLUDES="${CUDAToolkit_LIBRARY_ROOT}/include:${CUDAToolkit_LIBRARY_ROOT}/include/cccl")
# NCCL is a system/vendor library, discovered softly: the NCCL wrappers
# compile only when the library and its headers are present. The
# multi-GPU runtime makes it a hard requirement when it links it.
if(NCCL_FOUND)
  target_sources(openinfer_cuda PRIVATE nccl.cc)
  target_link_libraries(openinfer_cuda PUBLIC NCCL::NCCL)
  target_compile_definitions(openinfer_cuda PUBLIC OPENINFER_HAVE_NCCL=1)
endif()
