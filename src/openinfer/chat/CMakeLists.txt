# chat — chat templates and prompt tokenisation (roadmap §10.5).
openinfer_add_module_library(chat)
target_link_libraries(openinfer_chat PUBLIC openinfer_base openinfer_config openinfer_tokenizer)
