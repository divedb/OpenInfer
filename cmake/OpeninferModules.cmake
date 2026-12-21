# Module lists and the per-module target factory.

# Host-only modules; they must never link a CUDA-facing or gated module
# (audited by CheckLayering.cmake).
set(OPENINFER_HOST_MODULES base config model tokenizer chat engine disagg scheduler serving)

# Every module directory under src/openinfer/, in dependency order.
set(OPENINFER_ALL_MODULES
    base config model tokenizer chat engine cuda kernels runtime disagg
    scheduler serving python)

# Creates the static library `openinfer_<name>` from the sources given after
# `name`. A module whose milestone has not landed yet passes no sources; CMake
# refuses a sourceless STATIC library, so an empty placeholder translation unit
# is generated in the build tree for it until the module's CMakeLists.txt lists
# its real sources. Headers are included as "openinfer/<module>/<file>.h"
# from src/.
function(openinfer_add_module_library name)
  if(ARGC GREATER 1)
    set(_sources ${ARGN})
  else()
    set(_placeholder "${CMAKE_CURRENT_BINARY_DIR}/${name}_placeholder.cc")
    file(WRITE "${_placeholder}"
      "// Placeholder translation unit: module '${name}' has no sources yet.
      // Real sources arrive with the module's milestone in src/openinfer/${name}/.
      ")
    set(_sources "${_placeholder}")
  endif()
  add_library(openinfer_${name} STATIC ${_sources})
  set_target_properties(openinfer_${name} PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(openinfer_${name} PUBLIC "${PROJECT_SOURCE_DIR}/src")
  openinfer_target_warnings(openinfer_${name})
  openinfer_target_sanitizers(openinfer_${name})
endfunction()
