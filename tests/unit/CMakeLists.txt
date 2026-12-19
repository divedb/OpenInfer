# M01-T01 smoke test: a plain main (GoogleTest arrives with the third-party
# milestone M01-T03). It links every host module so the skeleton graph is
# exercised end to end.
add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test
                      PRIVATE infire_base infire_config infire_model
                              infire_tokenizer infire_chat infire_engine
                              infire_scheduler infire_serving)
infire_target_warnings(smoke_test)
add_test(NAME smoke_test COMMAND smoke_test)
set_tests_properties(smoke_test PROPERTIES LABELS "unit")
