# Benchmark tree. The skeleton links Google Benchmark
# plus the other approved libraries; real suites arrive with their modules.
add_executable(third_party_bench third_party_bench.cc)
target_link_libraries(third_party_bench
                      PRIVATE benchmark::benchmark
                              absl::status absl::statusor absl::strings
                              nlohmann_json::nlohmann_json)
openinfer_target_warnings(third_party_bench)
openinfer_target_sanitizers(third_party_bench)

add_executable(base_dynamic_bitset_bench base_dynamic_bitset_bench.cc)
target_link_libraries(base_dynamic_bitset_bench
                      PRIVATE benchmark::benchmark openinfer_base)
openinfer_target_warnings(base_dynamic_bitset_bench)
openinfer_target_sanitizers(base_dynamic_bitset_bench)

add_executable(base_chacha_rng_bench base_chacha_rng_bench.cc)
target_link_libraries(base_chacha_rng_bench
                      PRIVATE benchmark::benchmark openinfer_base)
openinfer_target_warnings(base_chacha_rng_bench)
openinfer_target_sanitizers(base_chacha_rng_bench)

add_executable(base_channels_bench base_channels_bench.cc)
target_link_libraries(base_channels_bench
                      PRIVATE benchmark::benchmark openinfer_base Threads::Threads)
openinfer_target_warnings(base_channels_bench)
openinfer_target_sanitizers(base_channels_bench)

add_executable(model_safetensors_bench model_safetensors_bench.cc)
target_link_libraries(model_safetensors_bench
                      PRIVATE benchmark::benchmark openinfer_model absl::strings)
openinfer_target_warnings(model_safetensors_bench)
openinfer_target_sanitizers(model_safetensors_bench)
