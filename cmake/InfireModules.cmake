# Module lists and the per-module target factory (roadmap §9, §10.14, §11).

# Host-only modules; they must never link a CUDA-facing or gated module
# (audited by CheckLayering.cmake).
set(INFIRE_HOST_MODULES base config model tokenizer chat engine scheduler serving)

# Every module directory under src/infire/, in dependency order (§9).
set(INFIRE_ALL_MODULES
    base config model tokenizer chat engine cuda kernels runtime scheduler
    serving disagg python)

# Creates the static library `infire_<name>`. The M01-T01 skeleton defines all
# modules with no sources yet; CMake refuses a sourceless STATIC library, so an
# empty placeholder translation unit is generated in the build tree until the
# module's milestone adds real sources in its directory. Headers are included
# as "infire/<module>/<file>.h" from src/.
function(infire_add_module_library name)
  set(_placeholder "${CMAKE_CURRENT_BINARY_DIR}/${name}_placeholder.cc")
  file(WRITE "${_placeholder}"
"// Placeholder translation unit: module '${name}' has no sources yet.
// Real sources arrive with the module's milestone in src/infire/${name}/.
")
  add_library(infire_${name} STATIC "${_placeholder}")
  set_target_properties(infire_${name} PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(infire_${name} PUBLIC "${PROJECT_SOURCE_DIR}/src")
  infire_target_warnings(infire_${name})
endfunction()
