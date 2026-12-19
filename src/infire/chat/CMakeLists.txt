# chat — chat templates and prompt tokenisation (roadmap §10.5).
infire_add_module_library(chat)
target_link_libraries(infire_chat PUBLIC infire_base infire_config infire_tokenizer)
