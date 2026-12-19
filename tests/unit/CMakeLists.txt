# M01-T01 smoke test: a plain main (GoogleTest arrives with the third-party
# milestone M01-T03). It links every host module so the skeleton graph is
# exercised end to end.
add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test
                      PRIVATE openinfer_base openinfer_config openinfer_model
                              openinfer_tokenizer openinfer_chat openinfer_engine
                              openinfer_scheduler openinfer_serving)
openinfer_target_warnings(smoke_test)
openinfer_target_sanitizers(smoke_test)
add_test(NAME smoke_test COMMAND smoke_test)
set_tests_properties(smoke_test PROPERTIES LABELS "unit")
