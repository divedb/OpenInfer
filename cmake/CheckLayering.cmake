# Configure-time layering audit (roadmap §11): host-only modules never link
# the CUDA-facing modules (cuda/kernels/runtime) or the gated optional modules
# (disagg/python). Audits the direct edges (LINK_LIBRARIES, which includes
# PRIVATE links, plus INTERFACE_LINK_LIBRARIES) of every host target; the
# include-path scan joins with CI in M01-T04.
#
# Note: the LINK_LIBS property is only populated at generate time, so it is
# useless for a configure-time check (learned in M01-T01).
function(openinfer_check_layering)
  set(_forbidden "")
  foreach(_module IN ITEMS cuda kernels runtime disagg python)
    if(TARGET openinfer_${_module})
      list(APPEND _forbidden "openinfer_${_module}")
    endif()
  endforeach()

  set(_host_targets "")
  foreach(_module IN LISTS OPENINFER_HOST_MODULES)
    if(NOT TARGET openinfer_${_module})
      message(FATAL_ERROR "layering: host module target openinfer_${_module} is missing")
    endif()
    list(APPEND _host_targets "openinfer_${_module}")
  endforeach()
  if(TARGET openinfer_server)
    list(APPEND _host_targets openinfer_server)
  endif()

  foreach(_target IN LISTS _host_targets)
    get_target_property(_direct "${_target}" LINK_LIBRARIES)
    get_target_property(_iface "${_target}" INTERFACE_LINK_LIBRARIES)
    set(_libs "")
    if(_direct)
      list(APPEND _libs ${_direct})
    endif()
    if(_iface)
      list(APPEND _libs ${_iface})
    endif()
    if(NOT _libs)
      continue()
    endif()
    foreach(_lib IN LISTS _libs)
      if(_lib IN_LIST _forbidden)
        message(FATAL_ERROR "layering: host-only target ${_target} links "
                "${_lib} (roadmap §11)")
      endif()
    endforeach()
  endforeach()
  message(STATUS "layering: host targets clear of CUDA-facing modules")
endfunction()
