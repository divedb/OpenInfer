# python — bindings (roadmap §10.13), INFIRE_ENABLE_PYTHON.
if(NOT INFIRE_ENABLE_PYTHON)
  return()
endif()

infire_add_module_library(python)
target_link_libraries(infire_python
                      PUBLIC infire_engine infire_runtime infire_model infire_tokenizer)
