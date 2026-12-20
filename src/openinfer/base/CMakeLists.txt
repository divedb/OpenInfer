# base — foundational utilities: status propagation macros, process logging,
# the bitset behind slot and page maps and the host bfloat16 type.
openinfer_add_module_library(base dynamic_bitset.cc logging.cc)
# The public headers include Abseil's status, log and check headers, so every
# consumer of openinfer_base inherits them.
target_link_libraries(openinfer_base
                      PUBLIC absl::base absl::check absl::log absl::log_globals
                             absl::log_initialize absl::status
                             absl::status_builder absl::status_macros
                             absl::statusor absl::strings)
