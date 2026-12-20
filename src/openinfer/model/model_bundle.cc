#include "openinfer/model/model_bundle.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/model/safetensors.h"

namespace openinfer::model {
namespace {

namespace fs = std::filesystem;

absl::StatusOr<std::string> ReadFile(const fs::path& path) {
  const std::ifstream in(path, std::ios::binary);
  if (!in) {
    return absl::NotFoundError(
        absl::StrCat("opening ", path.string(), ": cannot read"));
  }
  std::ostringstream contents;
  contents << in.rdbuf();
  if (in.bad()) {
    return absl::DataLossError(
        absl::StrCat("reading ", path.string(), " failed"));
  }
  return contents.str();
}

// `{"chat_template": "<string>"}`; anything else yields no template, as the
// reference's `if let Ok(...)` does.
std::optional<std::string> TokenizerConfigTemplate(std::string_view text) {
  const auto json =
      nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (!json.is_object()) {
    return std::nullopt;
  }
  const auto it = json.find("chat_template");
  if (it == json.end() || !it->is_string()) {
    return std::nullopt;
  }
  return it->get<std::string>();
}

// The `eos_token_id` of a generation_config.json: a number, a list, or
// absent.
std::vector<std::uint32_t> GenerationEos(std::string_view text) {
  const auto json =
      nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
  std::vector<std::uint32_t> ids;
  if (!json.is_object() || !json.contains("eos_token_id")) {
    return ids;
  }
  const auto add = [&ids](const nlohmann::json& value) {
    if (value.is_number_unsigned() &&
        value.get<std::uint64_t>() <= UINT32_MAX) {
      ids.push_back(static_cast<std::uint32_t>(value.get<std::uint64_t>()));
    }
  };
  const auto& eos = json.at("eos_token_id");
  if (eos.is_array()) {
    for (const auto& value : eos) {
      add(value);
    }
  } else {
    add(eos);
  }
  return ids;
}

// The files of a bundle directory that `Open` reads, in byte order of
// their names.
struct BundleFiles {
  std::optional<std::string> config_text;
  std::string config_path;
  std::optional<std::string> tokenizer_path;
  std::optional<std::string> config_template;
  std::optional<std::string> jinja_template;
  std::optional<std::string> generation_config;
  std::vector<fs::path> shard_paths;
};

absl::StatusOr<BundleFiles> ScanDirectory(std::string_view path) {
  std::error_code ec;
  const fs::directory_iterator iterator(fs::path(path), ec);
  if (ec) {
    return absl::NotFoundError(
        absl::StrCat("reading directory ", path, ": ", ec.message()));
  }
  std::vector<fs::path> entries;
  for (const fs::directory_entry& entry : iterator) {
    entries.push_back(entry.path());
  }
  std::ranges::sort(entries);

  BundleFiles files;
  for (const fs::path& entry : entries) {
    const std::string name = entry.filename().string();
    if (name == "config.json") {
      OPENINFER_ASSIGN_OR_RETURN(files.config_text, ReadFile(entry));
      files.config_path = entry.string();
    } else if (name == "tokenizer.json") {
      files.tokenizer_path = entry.string();
    } else if (name == "tokenizer_config.json") {
      OPENINFER_ASSIGN_OR_RETURN(const std::string text, ReadFile(entry));
      files.config_template = TokenizerConfigTemplate(text);
    } else if (name == "chat_template.jinja") {
      OPENINFER_ASSIGN_OR_RETURN(files.jinja_template, ReadFile(entry));
    } else if (name == "generation_config.json") {
      OPENINFER_ASSIGN_OR_RETURN(files.generation_config, ReadFile(entry));
    } else if (name.ends_with(".safetensors")) {
      files.shard_paths.push_back(entry);
    }
  }
  return files;
}

// Opens every shard on its own thread, as the reference does, and merges
// the tensors in directory order so the first error is deterministic.
absl::StatusOr<absl::flat_hash_map<std::string, Tensor>> OpenShards(
    const std::vector<fs::path>& paths, const base::MmapFile::Options& mmap) {
  std::vector<absl::StatusOr<std::vector<Tensor>>> opened(
      paths.size(), absl::UnknownError("not opened"));
  {
    std::vector<std::jthread> openers;
    openers.reserve(paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
      openers.emplace_back([&opened, &paths, &mmap, i] {
        opened[i] = OpenSafetensorsFile(paths[i].string(), mmap);
      });
    }
  }
  absl::flat_hash_map<std::string, Tensor> tensors;
  for (std::size_t i = 0; i < opened.size(); ++i) {
    OPENINFER_RETURN_IF_ERROR(opened[i].status());
    for (Tensor& tensor : *opened[i]) {
      const auto [it, inserted] = tensors.try_emplace(tensor.name(), tensor);
      if (!inserted) {
        return absl::InvalidArgumentError(absl::StrCat(
            "tensor ", it->first, " appears in both ",
            it->second.shard()->path(), " and ", paths[i].string()));
      }
    }
  }
  return tensors;
}

}  // namespace

std::string ShapeString(absl::Span<const std::size_t> shape) {
  return absl::StrCat("[", absl::StrJoin(shape, ", "), "]");
}

absl::StatusOr<ModelBundle> ModelBundle::Open(std::string_view path) {
  return Open(path, Options{});
}

absl::StatusOr<ModelBundle> ModelBundle::Open(std::string_view path,
                                              const Options& options) {
  OPENINFER_ASSIGN_OR_RETURN(BundleFiles files, ScanDirectory(path));
  OPENINFER_ASSIGN_OR_RETURN(auto tensors,
                             OpenShards(files.shard_paths, options.mmap));

  ModelBundle bundle;
  if (files.config_text.has_value()) {
    auto parsed = config::ModelConfig::Parse(*files.config_text);
    if (!parsed.ok()) {
      return base::WithContext(std::move(parsed).status(), "parsing ",
                               files.config_path);
    }
    bundle.config_ = *std::move(parsed);
  }
  bundle.tensors_ = std::move(tensors);
  if (!files.config_text.has_value()) {
    return absl::NotFoundError("missing configuration file config.json");
  }
  if (!files.tokenizer_path.has_value()) {
    return absl::NotFoundError("missing configuration file tokenizer.json");
  }
  if (bundle.tensors_.empty()) {
    return absl::NotFoundError("missing configuration file *.safetensors");
  }

  if (files.config_template.has_value() && files.jinja_template.has_value()) {
    LOG(WARNING) << "Warning: multiple chat templates found";
  }
  bundle.chat_template_ = files.jinja_template.has_value()
                              ? std::move(files.jinja_template)
                              : std::move(files.config_template);
  bundle.tokenizer_path_ = *std::move(files.tokenizer_path);
  if (bundle.config_.IsQwen() && files.generation_config.has_value()) {
    for (const std::uint32_t id : GenerationEos(*files.generation_config)) {
      if (!bundle.config_.IsEos(id)) {
        bundle.config_.eos_token_id.push_back(id);
      }
    }
  }
  return bundle;
}

std::vector<std::string> ModelBundle::SortedTensorNames() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, tensor] : tensors_) {
    names.push_back(name);
  }
  std::ranges::sort(names);
  return names;
}

absl::StatusOr<Tensor> ModelBundle::GetCheckedTensor(
    std::string_view name, absl::Span<const std::size_t> shape) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    return absl::NotFoundError(
        absl::StrCat("tensor ", name, " not found in directory"));
  }
  if (!std::ranges::equal(it->second.shape(), shape)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "expecting tensor of shape ", ShapeString(it->second.shape()),
        " but found tensor of shape ", ShapeString(shape)));
  }
  return it->second;
}

std::size_t ModelBundle::size() const {
  std::size_t total = 0;
  for (const auto& [name, tensor] : tensors_) {
    total += tensor.byte_size();
  }
  return total;
}

}  // namespace openinfer::model
