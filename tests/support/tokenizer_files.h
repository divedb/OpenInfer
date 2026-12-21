#ifndef OPENINFER_TESTS_SUPPORT_TOKENIZER_FILES_H_
#define OPENINFER_TESTS_SUPPORT_TOKENIZER_FILES_H_

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/tokenizer/hf_tokenizer.h"

namespace openinfer::testing {

inline nlohmann::json LoadJson(const std::string& path) {
  std::ifstream in(path);
  EXPECT_TRUE(in.good()) << path;
  return nlohmann::json::parse(in);
}

inline std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in.good()) << path;
  std::ostringstream bytes;
  bytes << in.rdbuf();
  return std::move(bytes).str();
}

/// The directory of external model files: `$OPENINFER_MODELS_DIR` or
/// `~/.cache/openinfer/models` (the README of tests/golden documents the
/// download).
inline std::string ModelsDir() {
  if (const char* from_env = std::getenv("OPENINFER_MODELS_DIR")) {
    return from_env;
  }
  const char* home = std::getenv("HOME");
  return home == nullptr ? std::string()
                         : absl::StrCat(home, "/.cache/openinfer/models");
}

/// A tokenizer.json the harness evaluated, or the reason it is unavailable.
struct TokenizerFile {
  std::string path;
  bool available = false;
  std::string unavailable_reason;
};

/// Resolves the tokenizer.json of the fixture directory `name`.
///
/// The two mock bundles live in tests/data; the three real tokenizers are
/// external inputs under the models directory (roadmap Q-05).
inline TokenizerFile TokenizerFileFor(std::string_view name) {
  if (name == "llama3-mock" || name == "llama4-mock") {
    const std::string path = absl::StrCat(OPENINFER_TEST_DATA_DIR, "/", name,
                                          "-bundle/tokenizer.json");
    return {path, true, {}};
  }
  const std::string path =
      absl::StrCat(ModelsDir(), "/", name, "/tokenizer.json");
  std::ifstream probe(path);
  if (!probe.good()) {
    return {path, false,
            absl::StrCat(path,
                         " is missing; download the tokenizer (tests/golden/"
                         "README.md, OPENINFER_MODELS_DIR override)")};
  }
  return {path, true, {}};
}

inline tokenizer::HfTokenizer LoadTokenizer(const std::string& path,
                                            bool encode_special) {
  SCOPED_TRACE(path);
  auto loaded = tokenizer::HfTokenizer::FromBytes(ReadFile(path)).value();
  EXPECT_TRUE(loaded.SetEncodeSpecialTokens(encode_special).ok());
  return loaded;
}

}  // namespace openinfer::testing

#endif  // OPENINFER_TESTS_SUPPORT_TOKENIZER_FILES_H_
