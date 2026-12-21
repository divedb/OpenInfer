# The chat tests drive the ported schema.rs unit tests and the template
# engine directly; the golden replays live in tests/differential.
openinfer_add_unit_test(chat_template_test openinfer_chat
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(prompt_test openinfer_chat
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(tool_calls_test openinfer_chat
                        nlohmann_json::nlohmann_json)
