# engine — CUDA-free engine API and host-side engine logic.
openinfer_add_module_library(engine kv_geometry.cc kv_page_manager.cc memory_planner.cc rope.cc
                             testing/executor_internals.cc
                             testing/mock_executor.cc
                             testing/fake_executor.cc testing/fake_cache.cc)
target_link_libraries(openinfer_engine PUBLIC openinfer_base openinfer_config)
# The rotary frequencies must match the reference bit for bit; contraction
# off keeps the compiler from fusing the reference's separate multiplies
# and adds into FMAs.
set_source_files_properties(rope.cc PROPERTIES COMPILE_OPTIONS
                                              "-ffp-contract=off")
