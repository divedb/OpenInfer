# tokenizer — tokenizer backend over tokenizers-cpp (roadmap §10.4, ADR-006).
openinfer_add_module_library(tokenizer)
target_link_libraries(openinfer_tokenizer PUBLIC openinfer_base)
