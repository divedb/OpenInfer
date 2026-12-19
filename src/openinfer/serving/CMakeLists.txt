# serving — HTTP server and application bootstrap (roadmap §10.11).
openinfer_add_module_library(serving)
target_link_libraries(openinfer_serving
                      PUBLIC openinfer_base openinfer_config openinfer_model openinfer_tokenizer
                             openinfer_chat openinfer_engine openinfer_scheduler)
