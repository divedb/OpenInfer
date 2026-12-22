# Third-party consumption.
#
# Every dependency is a pinned submodule under third_party/ (see
# third_party/VERSIONS.md for upstream commits and the fork policy). Upstreams
# are added with their test/install machinery disabled and EXCLUDE_FROM_ALL,
# so they compile only when a project target links them. The two
# single-library rules: exactly one GoogleTest (this submodule,
# never find_package) and exactly one JSON library (nlohmann — minja's
# bundled copy is internal to its header and never included by project code).

set(THIRD_PARTY_DIR "${PROJECT_SOURCE_DIR}/third_party")

# --- nlohmann/json (MIT) — the JSON library --------------------------------
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
add_subdirectory("${THIRD_PARTY_DIR}/nlohmann_json" EXCLUDE_FROM_ALL SYSTEM)

# --- Abseil (Apache-2.0) — status, sync, containers, logging ---------------
set(ABSL_ENABLE_TESTING OFF CACHE INTERNAL "")
set(ABSL_INSTALL OFF CACHE INTERNAL "")
# ASan changes the layout of Swiss tables and their iterators. Abseil and
# its callers must agree on that layout. TSan needs to see the lock and
# unlock operations in Abseil's mutex.cc.
block()
  if(OPENINFER_SANITIZER STREQUAL "address" OR
     OPENINFER_SANITIZER STREQUAL "thread")
    string(APPEND CMAKE_CXX_FLAGS " -fsanitize=${OPENINFER_SANITIZER}")
  endif()
  add_subdirectory("${THIRD_PARTY_DIR}/abseil-cpp" EXCLUDE_FROM_ALL SYSTEM)
endblock()

# --- CLI11 (BSD-3) — command-line parsing ----------------------------------
add_subdirectory("${THIRD_PARTY_DIR}/CLI11" EXCLUDE_FROM_ALL SYSTEM)

# --- minja (MIT) — chat templates ------------------------------------------
# Header-only; no upstream CMake target. minja includes <nlohmann/json.hpp>,
# so its interface exposes our JSON submodule (the single-copy rule).
add_library(openinfer_minja INTERFACE)
add_library(openinfer::minja ALIAS openinfer_minja)
target_include_directories(openinfer_minja SYSTEM INTERFACE
                           "${THIRD_PARTY_DIR}/minja/include")
target_link_libraries(openinfer_minja INTERFACE nlohmann_json::nlohmann_json)

# --- yalantinglibs coro_http (Apache-2.0) — the HTTP server (M07) -----------
# Consumed header-only through this interface target:
# the monorepo's top-level CMakeLists only builds anything when it is the
# project itself, and coro_http has no compiled sources — src/coro_http holds
# only examples. The serving spike re-evaluates a compiled setup.
find_package(Threads REQUIRED)
# Cinatra 0.3.0 reads an uninitialized WebSocket flag before dispatch when
# Content-Type is absent. Its public API can only set the flag to true.
# Keep the pinned checkout pristine. Mirror the sibling headers together
# because Cinatra mixes relative includes with <cinatra/...> includes.
set(cinatra_src "${THIRD_PARTY_DIR}/yalantinglibs/include/ylt/thirdparty/cinatra")
set(cinatra_include "${CMAKE_CURRENT_BINARY_DIR}/generated/coro_http")
file(GLOB cinatra_headers "${cinatra_src}/*.hpp" "${cinatra_src}/*.h")
foreach(header IN LISTS cinatra_headers)
  get_filename_component(name "${header}" NAME)
  set(output "${cinatra_include}/cinatra/${name}")
  if(name STREQUAL "coro_http_request.hpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
    file(READ "${header}" request)
    if(NOT request MATCHES "bool is_websocket_;")
      message(FATAL_ERROR "Recheck the Cinatra WebSocket initializer workaround")
    endif()
    string(REPLACE "bool is_websocket_;" "bool is_websocket_ = false;" request "${request}")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${request}" @ONLY)
  else()
    configure_file("${header}" "${output}" COPYONLY)
  endif()
endforeach()

add_library(openinfer_coro_http INTERFACE)
add_library(openinfer::coro_http ALIAS openinfer_coro_http)
target_include_directories(openinfer_coro_http SYSTEM INTERFACE
                           "${cinatra_include}"
                           "${THIRD_PARTY_DIR}/yalantinglibs/include"
                           "${THIRD_PARTY_DIR}/yalantinglibs/include/ylt/thirdparty")
target_compile_features(openinfer_coro_http INTERFACE cxx_std_20)
target_link_libraries(openinfer_coro_http INTERFACE Threads::Threads)

# --- async_simple (Apache-2.0, bundled in yalantinglibs) — coroutines -------
# The bundled include directory also supplies Asio's concurrent_channel.
# Base can use both sets of headers without pulling in the HTTP server.
add_library(openinfer_async_simple INTERFACE)
add_library(openinfer::async_simple ALIAS openinfer_async_simple)
target_include_directories(openinfer_async_simple SYSTEM INTERFACE
                           "${cinatra_include}"
                           "${THIRD_PARTY_DIR}/yalantinglibs/include/ylt/thirdparty")
target_compile_features(openinfer_async_simple INTERFACE cxx_std_20)

# --- GoogleTest (BSD-3) ----------------------------------------------------
if(OPENINFER_BUILD_TESTS)
  set(INSTALL_GTEST OFF CACHE INTERNAL "")
  add_subdirectory("${THIRD_PARTY_DIR}/googletest" EXCLUDE_FROM_ALL SYSTEM)
endif()

# --- Google Benchmark (Apache-2.0) ------------------------------------------
if(OPENINFER_BUILD_BENCHMARKS)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE INTERNAL "")
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE INTERNAL "")
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE INTERNAL "")
  add_subdirectory("${THIRD_PARTY_DIR}/benchmark" EXCLUDE_FROM_ALL SYSTEM)
endif()
