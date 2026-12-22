# serving — HTTP server and application bootstrap.
openinfer_add_module_library(serving schema.cc sse.cc response_format.cc
                             inference_handler.cc http_server.cc cli.cc model_thread.cc server_main.cc host_transfer.cc pd_handler.cc router.cc)
target_link_libraries(openinfer_serving
                      PUBLIC openinfer_base openinfer_config openinfer_model
                             openinfer_tokenizer openinfer_chat
                             nlohmann_json::nlohmann_json
                             openinfer_engine openinfer_scheduler openinfer::coro_http
                      PRIVATE CLI11::CLI11 absl::cleanup absl::time)
