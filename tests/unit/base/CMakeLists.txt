openinfer_add_unit_test(status_macros_test openinfer_base)
openinfer_add_unit_test(dynamic_bitset_test openinfer_base)
openinfer_add_unit_test(bfloat16_test openinfer_base)
openinfer_add_unit_test(chacha_rng_test openinfer_base)
# The channel tests drive async_simple Lazy coroutines (header-only, through
# openinfer_base) on the executors in test_executors.h.
openinfer_add_unit_test(bounded_queue_test openinfer_base)
openinfer_add_unit_test(token_stream_test openinfer_base)
openinfer_add_unit_test(mmap_file_test openinfer_base)
openinfer_add_unit_test(env_test openinfer_base)
openinfer_add_unit_test(logging_test GTest::gmock openinfer_base)
openinfer_add_unit_test(logging_stderr_test GTest::gmock openinfer_base)

# Each probe starts with uninitialized process-wide logging state.
add_executable(base_logging_probe logging_probe.cc)
target_link_libraries(base_logging_probe PRIVATE openinfer_base Threads::Threads)
openinfer_target_warnings(base_logging_probe)
openinfer_target_sanitizers(base_logging_probe)
add_dependencies(base_logging_stderr_test base_logging_probe)
target_compile_definitions(base_logging_stderr_test PRIVATE
                           OPENINFER_LOGGING_PROBE_PATH="$<TARGET_FILE:base_logging_probe>")
