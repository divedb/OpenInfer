#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/bfloat16.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/model_bundle.h"
#include "support/model_test_files.h"

namespace openinfer::model {
namespace {

using Json = nlohmann::json;
using testing::TempDir;

Json LoadFixture() {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) +
                   "/config/model_bundle.json");
  EXPECT_TRUE(in.good());
  return Json::parse(in);
}

std::string MockFile(const std::string& name) {
  return testing::ReadTestFile(
      absl::StrCat(OPENINFER_TEST_DATA_DIR, "/llama3-mock-bundle/", name));
}

std::string Bf16Hex(const Tensor& tensor) {
  const auto data = tensor.Data<base::BFloat16>();
  EXPECT_TRUE(data.ok()) << data.status();
  std::string hex;
  for (const base::BFloat16 value : *data) {
    absl::StrAppend(&hex, absl::Hex(value.ToBits(), absl::kZeroPad4));
  }
  return hex;
}

TEST(ModelBundleGoldenTest, MockBundlesMatchReference) {
  const Json fixture = LoadFixture();
  for (const Json& expected : fixture.at("bundles")) {
    const std::string name = expected.at("name");
    SCOPED_TRACE(name);
    const std::string dir = name == "llama3_mock_bundle" ? "llama3-mock-bundle"
                                                         : "llama4-mock-bundle";
    const auto bundle =
        ModelBundle::Open(std::string(OPENINFER_TEST_DATA_DIR) + "/" + dir);
    ASSERT_TRUE(bundle.ok()) << bundle.status();
    EXPECT_EQ(expected.at("size"), bundle->size());

    const std::vector<std::string> names = bundle->SortedTensorNames();
    const Json& tensors = expected.at("tensors");
    ASSERT_EQ(tensors.size(), names.size());
    for (std::size_t i = 0; i < names.size(); ++i) {
      const Tensor& tensor = bundle->tensors().at(names[i]);
      EXPECT_EQ(tensors[i].at("name"), names[i]);
      EXPECT_EQ(tensors[i].at("dtype"),
                std::string(SafetensorsDtypeName(tensor.dtype())));
      EXPECT_EQ(tensors[i].at("shape"), Json(tensor.shape()));
      EXPECT_EQ(tensors[i].at("byte_size"), tensor.byte_size());
      EXPECT_EQ(tensors[i].at("bf16_bits"), Bf16Hex(tensor));
    }

    for (const Json& check : expected.at("checked")) {
      SCOPED_TRACE(check.dump());
      const auto shape = check.at("shape").get<std::vector<std::size_t>>();
      const auto tensor =
          bundle->GetCheckedTensor(check.at("name").get<std::string>(), shape);
      if (check.at("ok").get<bool>()) {
        ASSERT_TRUE(tensor.ok()) << tensor.status();
        EXPECT_EQ(check.at("bf16_bits"), Bf16Hex(*tensor));
        EXPECT_FALSE(tensor->Data<std::uint8_t>().ok());
        EXPECT_FALSE(tensor->Data<std::uint32_t>().ok());
      } else {
        ASSERT_FALSE(tensor.ok());
        // The port fixes the reference's "execting" typo; otherwise the text
        // is the same.
        std::string message = check.at("error").at("message");
        if (message.starts_with("execting")) {
          message.replace(0, 8, "expecting");
        }
        EXPECT_EQ(message, std::string(tensor.status().message()));
      }
    }
  }
}

TEST(ModelBundleGoldenTest, OpenErrorsMatchReference) {
  const Json errors = LoadFixture().at("open_errors");
  struct Case {
    const char* name;
    bool tokenizer;
    bool shard;
    const char* config;
  };
  const std::string llama3 = MockFile("config.json");
  for (const Case& c :
       std::vector<Case>{{"empty_directory", false, false, nullptr},
                         {"missing_config", true, true, nullptr},
                         {"missing_tokenizer", false, true, llama3.c_str()},
                         {"missing_safetensors", true, false, llama3.c_str()},
                         {"invalid_config_json", true, true, "{ not json"},
                         {"config_not_an_object", true, true, "[1, 2]"}}) {
    SCOPED_TRACE(c.name);
    const TempDir dir;
    if (c.tokenizer) dir.Write("tokenizer.json", MockFile("tokenizer.json"));
    if (c.shard)
      dir.Write("model.safetensors", MockFile("model0001.safetensors"));
    if (c.config != nullptr) dir.Write("config.json", c.config);

    const auto bundle = ModelBundle::Open(dir.path().string());

    const Json& expected = errors.at(c.name);
    ASSERT_FALSE(expected.at("ok").get<bool>());
    ASSERT_FALSE(bundle.ok());
    const std::string message = expected.at("error").at("message");
    if (message.starts_with("missing configuration file")) {
      EXPECT_EQ(message, std::string(bundle.status().message()));
      EXPECT_EQ(bundle.status().code(), absl::StatusCode::kNotFound);
    } else {
      // A config error: the reference wraps serde's text as an io error.
      EXPECT_EQ(bundle.status().code(), absl::StatusCode::kInvalidArgument);
    }
  }
}

TEST(ModelBundleGoldenTest, ChatTemplatesMatchReference) {
  const Json templates = LoadFixture().at("chat_templates");
  struct Case {
    const char* name;
    const char* file;
    const char* contents;
  };
  for (const Case& c : std::vector<Case>{
           {"tokenizer_config_json", "tokenizer_config.json",
            R"({"chat_template": "{{ bos_token }}"})"},
           {"chat_template_jinja", "chat_template.jinja",
            "{{ messages | tojson }}"},
           {"tokenizer_config_without_template", "tokenizer_config.json",
            R"({"model_max_length": 4096})"},
           {"tokenizer_config_wrong_type", "tokenizer_config.json",
            R"({"chat_template": 5})"},
           {"tokenizer_config_invalid_json", "tokenizer_config.json",
            "{ not json"},
           {"none", nullptr, nullptr}}) {
    SCOPED_TRACE(c.name);
    const TempDir dir;
    dir.Write("tokenizer.json", MockFile("tokenizer.json"));
    dir.Write("model.safetensors", MockFile("model0001.safetensors"));
    dir.Write("config.json", MockFile("config.json"));
    if (c.file != nullptr) dir.Write(c.file, c.contents);

    const auto bundle = ModelBundle::Open(dir.path().string());

    ASSERT_TRUE(bundle.ok()) << bundle.status();
    const Json& expected = templates.at(c.name);
    if (expected.at("ok").get<bool>()) {
      EXPECT_EQ(expected.at("template"),
                bundle->chat_template().value_or("<none>"));
    } else {
      // The reference panics when asked; the port reports no template.
      EXPECT_TRUE(expected.at("panics").get<bool>());
      EXPECT_FALSE(bundle->chat_template().has_value());
    }
  }
}

}  // namespace
}  // namespace openinfer::model
