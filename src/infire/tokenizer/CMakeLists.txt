# tokenizer — tokenizer backend over tokenizers-cpp (roadmap §10.4, ADR-006).
infire_add_module_library(tokenizer)
target_link_libraries(infire_tokenizer PUBLIC infire_base)
