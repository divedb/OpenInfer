# config — model configuration and runtime options.
openinfer_add_module_library(config dtype.cc model_config.cc runtime_options.cc
                             topology.cc)
target_link_libraries(openinfer_config PUBLIC openinfer_base
                      PRIVATE nlohmann_json::nlohmann_json)
# RuntimeOptions accepts the PD test profile only in builds that include it.
if(OPENINFER_ENABLE_DISAGG_TEST_PROFILE)
  target_compile_definitions(openinfer_config PUBLIC OPENINFER_DISAGG_TEST_PROFILE_BUILT)
endif()
