# Project options (roadmap §14.1).

option(OPENINFER_BUILD_TESTS "Build the test tree" ON)
option(OPENINFER_BUILD_BENCHMARKS "Build the benchmark tree" ON)
option(OPENINFER_WERROR "Treat compiler warnings as errors (CI sets this)" OFF)
option(OPENINFER_LTO "Link-time optimisation in release; measure before enabling" OFF)

set(OPENINFER_SANITIZER "none" CACHE STRING
    "Sanitizer build: none|address|undefined|thread (host presets only)")
set_property(CACHE OPENINFER_SANITIZER PROPERTY STRINGS none address undefined thread)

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

# ccache hook (roadmap M01-T02): prefix every compilation with ccache when it
# is on PATH and not disabled. Presets and CI inherit this automatically.
option(OPENINFER_USE_CCACHE "Use ccache for compilations when available" ON)
if(OPENINFER_USE_CCACHE AND NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(OPENINFER_CCACHE_PROGRAM ccache)
  if(OPENINFER_CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${OPENINFER_CCACHE_PROGRAM}")
    message(STATUS "ccache: ${OPENINFER_CCACHE_PROGRAM}")
  endif()
endif()
