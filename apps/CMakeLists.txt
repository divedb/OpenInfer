# Standalone executables (roadmap §9). openinfer_server is a skeleton stub until
# the serving milestone (M06) fills it in; linking it already exercises the
# whole host module graph.
add_executable(openinfer_server openinfer_server.cc)
target_link_libraries(openinfer_server PRIVATE openinfer_serving)
openinfer_target_warnings(openinfer_server)
openinfer_target_sanitizers(openinfer_server)
