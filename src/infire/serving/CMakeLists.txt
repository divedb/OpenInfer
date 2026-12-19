# serving — HTTP server and application bootstrap (roadmap §10.11).
infire_add_module_library(serving)
target_link_libraries(infire_serving
                      PUBLIC infire_base infire_config infire_model infire_tokenizer
                             infire_chat infire_engine infire_scheduler)
