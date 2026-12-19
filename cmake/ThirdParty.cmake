# Third-party consumption (roadmap §12, §13; M01-T03).
#
# Every dependency is a pinned submodule under third_party/ (see
# third_party/VERSIONS.md for upstream commits and the fork policy). Upstreams
# are added with their test/install machinery disabled and EXCLUDE_FROM_ALL,
# so they compile only when a project target links them. The two
# single-library rules from §12: exactly one GoogleTest (this submodule,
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
add_subdirectory("${THIRD_PARTY_DIR}/abseil-cpp" EXCLUDE_FROM_ALL SYSTEM)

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
# Consumed header-only through this interface target (the M01-T03 risk note):
# the monorepo's top-level CMakeLists only builds anything when it is the
# project itself, and coro_http has no compiled sources — src/coro_http holds
# only examples. The M07-T02 serving spike re-evaluates a compiled setup.
find_package(Threads REQUIRED)
add_library(openinfer_coro_http INTERFACE)
add_library(openinfer::coro_http ALIAS openinfer_coro_http)
target_include_directories(openinfer_coro_http SYSTEM INTERFACE
                           "${THIRD_PARTY_DIR}/yalantinglibs/include"
                           "${THIRD_PARTY_DIR}/yalantinglibs/include/ylt/thirdparty")
target_compile_features(openinfer_coro_http INTERFACE cxx_std_20)
target_link_libraries(openinfer_coro_http INTERFACE Threads::Threads)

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
