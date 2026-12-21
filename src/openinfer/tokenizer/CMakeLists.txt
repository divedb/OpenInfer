add_subdirectory(ffi)
openinfer_add_module_library(tokenizer hf_tokenizer.cc stream_decoder.cc)
target_link_libraries(openinfer_tokenizer PUBLIC openinfer_base
                      PRIVATE openinfer_tokenizer_ffi absl::cleanup)
