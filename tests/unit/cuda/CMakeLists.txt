# CUDA platform layer unit tests. The suite runs real GPU work; every
# case skips cleanly through test_support.h when no device is present.
openinfer_add_unit_test(device_test openinfer_cuda)
openinfer_add_unit_test(stream_event_test openinfer_cuda)
openinfer_add_unit_test(memory_test openinfer_cuda)
openinfer_add_unit_test(vmm_test openinfer_cuda)
openinfer_add_unit_test(multicast_test openinfer_cuda)
openinfer_add_unit_test(program_module_test openinfer_cuda)
openinfer_add_unit_test(graph_test openinfer_cuda)
openinfer_add_unit_test(tensor_map_test openinfer_cuda)
openinfer_add_unit_test(cublas_lt_test openinfer_cuda)
openinfer_add_unit_test(nvtx_test openinfer_cuda)
openinfer_add_unit_test(multi_gpu_test openinfer_cuda)
if(NCCL_FOUND)
  openinfer_add_unit_test(nccl_test openinfer_cuda)
endif()

# The driver allocates one-time internal state that outlives LeakSanitizer's
# exit check; leaks whose stacks sit inside libcuda are suppressed while
# everything in our own frames stays checked.
file(WRITE "${CMAKE_BINARY_DIR}/cuda_lsan_suppressions.txt" "leak:libcuda\n")
set_tests_properties(
    cuda_device_test cuda_stream_event_test cuda_memory_test cuda_vmm_test
    cuda_multicast_test cuda_program_module_test cuda_graph_test
    cuda_tensor_map_test cuda_cublas_lt_test cuda_nvtx_test cuda_multi_gpu_test
    PROPERTIES ENVIRONMENT
               "LSAN_OPTIONS=suppressions=${CMAKE_BINARY_DIR}/cuda_lsan_suppressions.txt")
if(NCCL_FOUND)
  # NCCL additionally disables the exit leak scan: its one-time
  # allocations report stacks without module names, which no suppression
  # can match. Access checking stays on; the other cuda tests keep the
  # leak scan.
  set_tests_properties(
      cuda_nccl_test
      PROPERTIES ENVIRONMENT
                 "LSAN_OPTIONS=suppressions=${CMAKE_BINARY_DIR}/cuda_lsan_suppressions.txt:detect_leaks=0")
endif()
