# kernels — the kernel tree's build side: the frozen host/device ABI
# structs, the peer-collective gate, and the NVRTC dispatch (source
# embedding, manifest families, the kernel compiler). The launchers that
# call the kernels live in the runtime module (they hold TensorViews).
set(OPENINFER_KERNEL_SOURCES
    ${CMAKE_SOURCE_DIR}/kernels/manifest.json
    ${CMAKE_SOURCE_DIR}/kernels/ops/inference.cu
    ${CMAKE_SOURCE_DIR}/kernels/ops/ptx.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/reduce.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/experts_continuation.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/tensor_tiles_common.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/barrier.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/tma_pipeline.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/fa3_primitives.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/fa3_exact.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/mla_decode.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/peer_allreduce.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/wgmma_acc.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/shared_memory_tile.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/sm80/entry.cu
    ${CMAKE_SOURCE_DIR}/kernels/ops/sm80/defs.cuh
    ${CMAKE_SOURCE_DIR}/kernels/ops/sm80/shared.cuh)

openinfer_add_module_library(kernels jit/embedded_sources.cc
                             jit/kernel_compiler.cc jit/kernel_family.cc
                             peer_allreduce.cc)
target_link_libraries(openinfer_kernels
                      PUBLIC openinfer_base openinfer_cuda
                             nlohmann_json::nlohmann_json)
openinfer_embed_kernel_sources(openinfer_kernels
                                ${OPENINFER_KERNEL_SOURCES})
