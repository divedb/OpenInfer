# kernels — the kernel tree's build side: the frozen host/device ABI
# structs, the peer-collective gate, and the NVRTC dispatch (source
# embedding, manifest families, the kernel compiler). The launchers that
# call the kernels live in the runtime module (they hold TensorViews).
set(_manifest "${CMAKE_SOURCE_DIR}/kernels/manifest.json")
file(READ "${_manifest}" _json)
string(JSON _count LENGTH "${_json}" families)
math(EXPR _last "${_count} - 1")
set(OPENINFER_KERNEL_SOURCES "${_manifest}")
foreach(i RANGE ${_last})
  string(JSON _count LENGTH "${_json}" families ${i} sources)
  math(EXPR _end "${_count} - 1")
  foreach(j RANGE ${_end})
    string(JSON _file GET "${_json}" families ${i} sources ${j} file)
    list(APPEND OPENINFER_KERNEL_SOURCES "${CMAKE_SOURCE_DIR}/kernels/${_file}")
  endforeach()
endforeach()
list(REMOVE_DUPLICATES OPENINFER_KERNEL_SOURCES)

openinfer_add_module_library(kernels jit/embedded_sources.cc
                             jit/kernel_compiler.cc jit/kernel_family.cc
                             peer_allreduce.cc)
target_link_libraries(openinfer_kernels
                      PUBLIC openinfer_base openinfer_cuda
                             nlohmann_json::nlohmann_json)
openinfer_embed_kernel_sources(openinfer_kernels
                                ${OPENINFER_KERNEL_SOURCES})
