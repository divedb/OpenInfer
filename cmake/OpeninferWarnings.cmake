# The warning profile (roadmap §14.1), applied to project targets only —
# never to third-party subdirectories.
function(openinfer_target_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
                           -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                           -Wsign-conversion -Wnon-virtual-dtor -Wold-style-cast
                           -Woverloaded-virtual -Wnull-dereference)
    if(OPENINFER_WERROR)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  else()
    message(WARNING "openinfer: no warning profile for compiler "
            "'${CMAKE_CXX_COMPILER_ID}'; target ${target} gets the defaults")
  endif()
endfunction()
