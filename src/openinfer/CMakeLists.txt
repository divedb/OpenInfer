# One subdirectory per module (roadmap §9). The CUDA-gated modules return
# early when their option is off; the optional modules likewise.
foreach(_module IN LISTS OPENINFER_ALL_MODULES)
  add_subdirectory("${_module}")
endforeach()
