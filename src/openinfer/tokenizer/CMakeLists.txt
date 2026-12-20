# tokenizer — tokenizer backend over tokenizers-cpp.
openinfer_add_module_library(tokenizer)
target_link_libraries(openinfer_tokenizer PUBLIC openinfer_base)
