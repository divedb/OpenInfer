# Standalone executables. openinfer_server is a skeleton stub until
# the serving milestone fills it in; linking it already exercises the
# whole host module graph.
add_executable(openinfer_server openinfer_server.cc)
target_link_libraries(openinfer_server PRIVATE openinfer_serving)
openinfer_target_warnings(openinfer_server)
openinfer_target_sanitizers(openinfer_server)

# Prints a bundle's tensors as nested JSON, byte for byte like the
# reference's tensor-layout tool.
add_executable(tensor_layout tensor_layout.cc)
target_link_libraries(tensor_layout PRIVATE openinfer_model CLI11::CLI11
                                            nlohmann_json::nlohmann_json)
openinfer_target_warnings(tensor_layout)
openinfer_target_sanitizers(tensor_layout)
