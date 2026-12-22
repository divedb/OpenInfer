# runtime — the GPU runtime core: shapes and tensor views, the compute
# arena, per-GPU execution contexts and their tensor-parallel sets.
openinfer_add_module_library(runtime cuda_context.cc shape.cc
                             work_stream_set.cc)
target_link_libraries(openinfer_runtime
                      PUBLIC openinfer_base openinfer_config openinfer_model
                             openinfer_engine openinfer_cuda openinfer_kernels)
