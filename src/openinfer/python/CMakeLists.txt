# python — bindings (roadmap §10.13), OPENINFER_ENABLE_PYTHON.
if(NOT OPENINFER_ENABLE_PYTHON)
  return()
endif()

openinfer_add_module_library(python)
target_link_libraries(openinfer_python
                      PUBLIC openinfer_engine openinfer_runtime openinfer_model openinfer_tokenizer)
