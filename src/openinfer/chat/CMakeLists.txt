# chat — chat templates and prompt tokenisation.
openinfer_add_module_library(chat)
target_link_libraries(openinfer_chat PUBLIC openinfer_base openinfer_config openinfer_tokenizer)
