cmake_minimum_required(VERSION 3.28)

project(infire VERSION 0.1.0 LANGUAGES CXX)

# Global language settings (roadmap §14.1): C++23, standard-required, no
# extensions, compile_commands.json for clangd.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(InfireOptions)
include(InfireWarnings)
include(InfireModules)
include(CheckLayering)

add_subdirectory(src/infire)
add_subdirectory(apps)
if(INFIRE_BUILD_TESTS)
  # Top-level enable_testing(): without it add_test() is ignored and ctest
  # finds nothing (learned the hard way in M01-T01).
  enable_testing()
  add_subdirectory(tests)
endif()
if(INFIRE_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# Audits the module graph once every module target exists (roadmap §11).
infire_check_layering()
