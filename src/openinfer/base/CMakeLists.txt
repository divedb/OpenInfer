# base — foundational utilities: status propagation macros, process logging,
# the bitset behind slot and page maps, the host bfloat16 type and the
# Rust-compatible ChaCha20 generator and float sampling.
openinfer_add_module_library(base chacha_rng.cc dynamic_bitset.cc logging.cc
                             rust_rand.cc)
# The public headers include Abseil's status, log and check headers, so every
# consumer of openinfer_base inherits them.
target_link_libraries(openinfer_base
                      PUBLIC absl::base absl::check absl::int128 absl::log
                             absl::log_globals absl::log_initialize absl::span
                             absl::status absl::status_builder
                             absl::status_macros absl::statusor absl::strings)
