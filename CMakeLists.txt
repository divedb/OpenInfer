cmake_minimum_required(VERSION 3.28)

project(openinfer VERSION 0.1.0 LANGUAGES CXX)

# Global language settings (roadmap §14.1): C++23, standard-required, no
# extensions, compile_commands.json for clangd.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(OpeninferOptions)
include(OpeninferWarnings)
include(OpeninferModules)
include(Sanitizers)
include(CheckLayering)
include(ThirdParty)
include(Cuda)

add_subdirectory(src/openinfer)
add_subdirectory(apps)
if(OPENINFER_BUILD_TESTS)
  # Top-level enable_testing(): without it add_test() is ignored and ctest
  # finds nothing (learned the hard way in M01-T01).
  enable_testing()
  add_subdirectory(tests)
endif()
if(OPENINFER_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# Audits the module graph once every module target exists (roadmap §11).
openinfer_check_layering()
