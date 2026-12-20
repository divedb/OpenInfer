# base — foundational utilities: status propagation macros, process logging,
# the bitset behind slot and page maps, the host bfloat16 type, the
# Rust-compatible ChaCha20 generator and float sampling, and the channels
# between HTTP handlers and the model thread.
openinfer_add_module_library(base chacha_rng.cc dynamic_bitset.cc logging.cc
                             rust_rand.cc token_stream.cc)
# The public headers include Abseil's status, log, check and synchronization
# headers and async_simple's executor, so every consumer of openinfer_base
# inherits them.
target_link_libraries(openinfer_base
                      PUBLIC absl::base absl::check absl::int128 absl::log
                             absl::log_globals absl::log_initialize absl::span
                             absl::status absl::status_builder
                             absl::status_macros absl::statusor absl::strings
                             absl::synchronization openinfer::async_simple)
