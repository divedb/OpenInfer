# Runtime core unit tests: shapes and reshape strides are host-only;
# tensor views, the compute arena and the context sets run real GPU work
# and skip without a device.
openinfer_add_unit_test(shape_test openinfer_runtime)
openinfer_add_unit_test(tensor_view_test openinfer_runtime)
openinfer_add_unit_test(compute_arena_test openinfer_runtime
                        openinfer_config openinfer_engine)
openinfer_add_unit_test(cuda_context_test openinfer_runtime)
openinfer_cuda_test_environment(runtime_tensor_view_test runtime_compute_arena_test runtime_cuda_context_test)
