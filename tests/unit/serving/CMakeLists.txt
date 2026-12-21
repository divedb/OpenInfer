# The serving tests drive the SSE wire format and the response schema; the
# golden replays live in tests/differential.
openinfer_add_unit_test(sse_test openinfer_serving
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(schema_test openinfer_serving
                        nlohmann_json::nlohmann_json)
