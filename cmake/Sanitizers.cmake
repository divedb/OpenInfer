# Sanitizer support (roadmap §14.1/§14.3), driven by OPENINFER_SANITIZER:
# none | address | undefined | thread. Host-only presets use these; CUDA
# builds use ASAN only (the driver produces TSAN false positives).
#
# Applied per project target via openinfer_target_sanitizers(), which every
# target created through openinfer_add_module_library() plus the apps and
# tests call alongside openinfer_target_warnings().
function(openinfer_target_sanitizers target)
    if(OPENINFER_SANITIZER STREQUAL "none")
        return()
    endif()

    if(NOT OPENINFER_SANITIZER MATCHES "^(address|undefined|thread)$")
        message(FATAL_ERROR "OPENINFER_SANITIZER='${OPENINFER_SANITIZER}' is not "
                "one of none|address|undefined|thread")
    endif()

    set(_flags -fsanitize=${OPENINFER_SANITIZER} -fno-omit-frame-pointer -g)
    target_compile_options(${target} PRIVATE ${_flags})
    target_link_options(${target} PRIVATE -fsanitize=${OPENINFER_SANITIZER})

    # UBSAN should fail loudly instead of printing and continuing.
    if(OPENINFER_SANITIZER STREQUAL "undefined")
        target_compile_options(${target} PRIVATE -fno-sanitize-recover=all)
    endif()

    message(STATUS "sanitizers: ${target} <- ${OPENINFER_SANITIZER}")
endfunction()
