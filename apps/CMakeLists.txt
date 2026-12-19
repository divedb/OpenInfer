# Standalone executables (roadmap §9). infire_server is a skeleton stub until
# the serving milestone (M06) fills it in; linking it already exercises the
# whole host module graph.
add_executable(infire_server infire_server.cc)
target_link_libraries(infire_server PRIVATE infire_serving)
infire_target_warnings(infire_server)
