# Project options (roadmap §14.1).

option(OPENINFER_BUILD_TESTS "Build the test tree" ON)
option(OPENINFER_BUILD_BENCHMARKS "Build the benchmark tree" ON)
option(OPENINFER_WERROR "Treat compiler warnings as errors (CI sets this)" OFF)
option(OPENINFER_LTO "Link-time optimisation in release; measure before enabling" OFF)

set(OPENINFER_SANITIZER "none" CACHE STRING
    "Sanitizer build: none|address|undefined|thread (wired up in M01-T02)")
set_property(CACHE OPENINFER_SANITIZER PROPERTY STRINGS none address undefined thread)
if(NOT OPENINFER_SANITIZER STREQUAL "none")
  message(FATAL_ERROR
          "OPENINFER_SANITIZER='${OPENINFER_SANITIZER}' is reserved; sanitizer support "
          "lands in M01-T02 (roadmap §14.1)")
endif()

option(OPENINFER_ENABLE_DISAGG "Build the disaggregated prefill/decode module" OFF)
option(OPENINFER_ENABLE_PYTHON "Build the Python bindings" OFF)
option(OPENINFER_ENABLE_SM80_KERNELS
       "Experimental SM80 kernel family (dev/CI cuda presets only; ADR-014)" OFF)
option(OPENINFER_ENABLE_DISAGG_TEST_PROFILE
       "Disaggregation test profile (ADR-015)" OFF)
set(OPENINFER_NVRTC_INCLUDE_DIRS "" CACHE STRING
    "Extra NVRTC include dirs; the kernel-tree defaults arrive with M08")

# OPENINFER_ENABLE_CUDA defaults to ON when a CUDA toolkit is discoverable and
# the host presets force it OFF. Full discovery (FindNCCL etc.) is M01-T05;
# until then the CUDA modules carry no sources, so an empty toolkit is fine.
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
  set(_openinfer_cuda_default ON)
else()
  set(_openinfer_cuda_default OFF)
endif()
option(OPENINFER_ENABLE_CUDA "Build the CUDA-dependent modules (cuda, kernels, runtime)"
       ${_openinfer_cuda_default})
unset(_openinfer_cuda_default)
