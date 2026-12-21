# The wrapper and the streaming decoder drive the same vendored crate; the
# tests build a byte-level identity tokenizer.json in memory (the harness's
# recipe), so no fixture file is needed here.
openinfer_add_unit_test(hf_tokenizer_test openinfer_tokenizer
                        nlohmann_json::nlohmann_json)
openinfer_add_unit_test(stream_decoder_test openinfer_tokenizer
                        nlohmann_json::nlohmann_json)
