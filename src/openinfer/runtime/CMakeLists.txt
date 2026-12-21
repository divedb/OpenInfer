# runtime — GPU runtime, layers, pipeline, executor.
openinfer_add_module_library(runtime)
target_link_libraries(openinfer_runtime
                      PUBLIC openinfer_base openinfer_config openinfer_model openinfer_engine
                             openinfer_cuda openinfer_kernels)
