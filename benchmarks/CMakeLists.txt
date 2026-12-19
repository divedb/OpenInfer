# Benchmark tree (roadmap §9). The M01-T03 skeleton links Google Benchmark
# plus the other approved libraries; real suites arrive with their modules.
add_executable(third_party_bench third_party_bench.cc)
target_link_libraries(third_party_bench
                      PRIVATE benchmark::benchmark
                              absl::status absl::statusor absl::strings
                              nlohmann_json::nlohmann_json)
openinfer_target_warnings(third_party_bench)
openinfer_target_sanitizers(third_party_bench)
