#ifndef OPENINFER_TESTS_SUPPORT_IDENTITY_TOKENIZER_H_
#define OPENINFER_TESTS_SUPPORT_IDENTITY_TOKENIZER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace openinfer::testing {

/// \brief GPT-2 byte-level alphabet, the recipe of the harness's
/// byte-identity tokenizer: printable bytes map to their own code points,
/// the rest to code points 256.. in byte order.
inline std::vector<std::string> ByteAlphabet() {
  // The two-byte UTF-8 encoding of a code point in 0x80..0x43F.
  const auto utf8 = [](std::uint32_t code_point) {
    if (code_point < 0x80) {
      return std::string(1, static_cast<char>(code_point));
    }
    return std::string({static_cast<char>(0xC0 | (code_point >> 6)),
                        static_cast<char>(0x80 | (code_point & 0x3F))});
  };

  std::vector<std::string> alphabet;
  std::uint32_t extra = 0;
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
        (byte >= 174 && byte <= 255)) {
      alphabet.push_back(utf8(byte));
    } else {
      alphabet.push_back(utf8(256 + extra++));
    }
  }
  return alphabet;
}

/// \brief Builds the tokenizer.json of a byte-level BPE with one token per
/// byte.
///
/// \param added_tokens The `added_tokens` member; empty is the harness's
///        byte-identity tokenizer, the marker entry of
///        `MarkerTokenizerJson()` is the unit-test variant.
/// \return The JSON text of the tokenizer.
inline std::string IdentityTokenizerJson(const nlohmann::json& added_tokens) {
  nlohmann::json vocab = nlohmann::json::object();
  const std::vector<std::string> alphabet = ByteAlphabet();
  for (std::size_t id = 0; id < alphabet.size(); ++id) {
    vocab[alphabet[id]] = id;
  }
  const nlohmann::json tokenizer = nlohmann::json{
      {"version", "1.0"},
      {"truncation", nullptr},
      {"padding", nullptr},
      {"added_tokens", added_tokens},
      {"normalizer", nullptr},
      {"pre_tokenizer", nlohmann::json{{"type", "ByteLevel"},
                                       {"add_prefix_space", false},
                                       {"trim_offsets", true},
                                       {"use_regex", false}}},
      {"post_processor", nullptr},
      {"decoder", nlohmann::json{{"type", "ByteLevel"},
                                 {"add_prefix_space", false},
                                 {"trim_offsets", true},
                                 {"use_regex", false}}},
      {"model", nlohmann::json{{"type", "BPE"},
                               {"dropout", nullptr},
                               {"unk_token", nullptr},
                               {"continuing_subword_prefix", nullptr},
                               {"end_of_word_suffix", nullptr},
                               {"fuse_unk", false},
                               {"byte_fallback", false},
                               {"ignore_merges", false},
                               {"vocab", vocab},
                               {"merges", nlohmann::json::array()}}},
  };
  return tokenizer.dump();
}

/// \brief The harness's byte-identity tokenizer: one token per byte, no
/// added tokens.
///
/// `decode(encode(text)) == text` for every UTF-8 string and the ids are the
/// GPT-2 byte-level alphabet indices, exactly what the golden tokenize
/// fixtures record.
inline std::string ByteIdentityTokenizerJson() {
  return IdentityTokenizerJson(nlohmann::json::array());
}

/// \brief The byte-identity tokenizer plus the special added token
/// "<|special|>" at id 256, for the unit tests.
///
/// The marker makes `SetEncodeSpecialTokens` and `Decode`'s
/// `skip_special_tokens` observable; printable-ASCII ids still equal their
/// byte values.
inline std::string MarkerTokenizerJson() {
  return IdentityTokenizerJson(nlohmann::json::array({nlohmann::json{
      {"id", 256},
      {"content", "<|special|>"},
      {"single_word", false},
      {"lstrip", false},
      {"rstrip", false},
      {"special", true},
      {"normalized", false},
  }}));
}

/// \brief The empty WordLevel tokenizer, the state of the reference's
/// `Tokenizer::new(WordLevel::default())`.
///
/// The vocabulary is empty and the `[UNK]` token is not in it, so every
/// encode of real text fails with the crate's `MissingUnkToken` — exactly
/// the tokenizer the reference's unit tests use.
inline std::string WordLevelTokenizerJson() {
  const nlohmann::json tokenizer = nlohmann::json{
      {"version", "1.0"},
      {"truncation", nullptr},
      {"padding", nullptr},
      {"added_tokens", nlohmann::json::array()},
      {"normalizer", nullptr},
      {"pre_tokenizer", nullptr},
      {"post_processor", nullptr},
      {"decoder", nullptr},
      {"model", nlohmann::json{{"type", "WordLevel"},
                               {"vocab", nlohmann::json::object()},
                               {"unk_token", "<unk>"}}},
  };
  return tokenizer.dump();
}

}  // namespace openinfer::testing

#endif  // OPENINFER_TESTS_SUPPORT_IDENTITY_TOKENIZER_H_
