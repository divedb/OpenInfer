# disagg — disaggregated prefill/decode. The host protocol, layouts and
# transfer state machine build unconditionally; the GPU transport
# (Mooncake) links separately when its milestone lands.
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
openinfer_add_module_library(disagg sha256.cc layout.cc protocol.cc
                             kv_transfer.cc)
target_link_libraries(openinfer_disagg PUBLIC openinfer_base
                                        openinfer_config openinfer_engine
                      PRIVATE nlohmann_json::nlohmann_json OpenSSL::Crypto)
