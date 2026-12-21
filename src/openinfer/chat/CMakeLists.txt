# chat — chat templates and prompt tokenisation.
openinfer_add_module_library(chat chat_template.cc prompt.cc
                             template_syntax.cc tool_calls.cc)
target_link_libraries(openinfer_chat PUBLIC openinfer_base openinfer_config
                                       openinfer_tokenizer nlohmann_json::nlohmann_json
                      PRIVATE openinfer::minja absl::cleanup absl::time)
