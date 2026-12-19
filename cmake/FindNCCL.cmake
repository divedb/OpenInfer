# FindNCCL — locate the NCCL library (roadmap §12.2: system/vendor, never a
# submodule). Hints: the NCCL_HOME / NCCL_ROOT variables or environment, then
# the default system locations (the CUDA toolkit's directory is covered by
# the standard prefixes).
#
# Sets NCCL_FOUND, NCCL_INCLUDE_DIRS, NCCL_LIBRARIES, NCCL_VERSION and the
# imported target NCCL::NCCL.

find_path(NCCL_INCLUDE_DIR NAMES nccl.h
          HINTS ${NCCL_HOME} ${NCCL_ROOT}
          ENV NCCL_HOME ENV NCCL_ROOT
          PATH_SUFFIXES include)

find_library(NCCL_LIBRARY NAMES nccl
             HINTS ${NCCL_HOME} ${NCCL_ROOT}
             ENV NCCL_HOME ENV NCCL_ROOT
             PATH_SUFFIXES lib lib64)

if(NCCL_INCLUDE_DIR AND EXISTS "${NCCL_INCLUDE_DIR}/nccl.h")
  file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _nccl_major
       REGEX "^#define NCCL_MAJOR [0-9]+$")
  file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _nccl_minor
       REGEX "^#define NCCL_MINOR [0-9]+$")
  file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _nccl_patch
       REGEX "^#define NCCL_PATCH [0-9]+$")
  string(REGEX REPLACE "^#define NCCL_MAJOR ([0-9]+)$" "\\1" _nccl_major "${_nccl_major}")
  string(REGEX REPLACE "^#define NCCL_MINOR ([0-9]+)$" "\\1" _nccl_minor "${_nccl_minor}")
  string(REGEX REPLACE "^#define NCCL_PATCH ([0-9]+)$" "\\1" _nccl_patch "${_nccl_patch}")
  set(NCCL_VERSION "${_nccl_major}.${_nccl_minor}.${_nccl_patch}")
  unset(_nccl_major)
  unset(_nccl_minor)
  unset(_nccl_patch)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(NCCL
                                  REQUIRED_VARS NCCL_LIBRARY NCCL_INCLUDE_DIR
                                  VERSION_VAR NCCL_VERSION)

if(NCCL_FOUND)
  set(NCCL_INCLUDE_DIRS ${NCCL_INCLUDE_DIR})
  set(NCCL_LIBRARIES ${NCCL_LIBRARY})
  if(NOT TARGET NCCL::NCCL)
    add_library(NCCL::NCCL UNKNOWN IMPORTED)
    set_target_properties(NCCL::NCCL PROPERTIES
                          IMPORTED_LOCATION "${NCCL_LIBRARY}"
                          INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
  endif()
endif()

mark_as_advanced(NCCL_INCLUDE_DIR NCCL_LIBRARY)
