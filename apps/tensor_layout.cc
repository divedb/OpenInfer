#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "CLI/CLI.hpp"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/logging.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/model_bundle.h"
#include "openinfer/model/tensor.h"

namespace {

enum class Output : std::uint8_t { kShape, kBytes, kMb };

std::string OutputValue(Output output, const openinfer::model::Tensor& tensor) {
  switch (output) {
    case Output::kShape:
      return absl::StrCat(
          openinfer::model::SafetensorsDtypeName(tensor.dtype()), " ",
          openinfer::model::ShapeString(tensor.shape()));
    case Output::kBytes:
      return absl::StrCat(tensor.byte_size());
    case Output::kMb:
      return absl::StrFormat(
          "%.2f MB",
          static_cast<double>(tensor.byte_size()) / (1024.0 * 1024.0));
  }
  return {};
}

// Places `value` at the dotted `path`, as the reference does: an existing
// leaf on the way stops the insertion, a leaf replaces whatever was there.
// nlohmann::json objects keep keys in byte order, like serde_json's map.
void Insert(nlohmann::json& layout, const std::vector<std::string_view>& path,
            const std::string& value) {
  nlohmann::json* node = &layout;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    nlohmann::json& entry = (*node)[std::string(path[i])];
    if (entry.is_null()) {
      entry = nlohmann::json::object();
    }
    if (!entry.is_object()) {
      return;
    }
    node = &entry;
  }
  (*node)[std::string(path.back())] = value;
}

int Run(int argc, char** argv) {
  CLI::App app{"Print model's tensor layout", "tensor-layout"};
  std::string model_path;
  Output output = Output::kShape;
  app.add_option("MODEL_PATH", model_path, "Path to the model bundle")
      ->required();
  app.add_option("-o,--output", output,
                 "Choose the output format: 'shape', 'bytes', or 'mb'")
      ->required()
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, Output>{{"shape", Output::kShape},
                                        {"bytes", Output::kBytes},
                                        {"mb", Output::kMb}},
          CLI::ignore_case));
  CLI11_PARSE(app, argc, argv);

  const auto bundle = openinfer::model::ModelBundle::Open(model_path);
  if (!bundle.ok()) {
    LOG(ERROR) << "failed to open the model bundle: " << bundle.status();
    return 1;
  }
  // Sorted so that the reference's undefined order on conflicting paths
  // (`a` and `a.b`) becomes a fixed one.
  nlohmann::json layout = nlohmann::json::object();
  for (const std::string& name : bundle->SortedTensorNames()) {
    const std::vector<std::string_view> path = absl::StrSplit(name, '.');
    Insert(layout, path, OutputValue(output, bundle->tensors().at(name)));
  }
  const std::string text = layout.dump(2) + "\n";
  return std::fwrite(text.data(), 1, text.size(), stdout) == text.size() ? 0
                                                                         : 1;
}

}  // namespace

int main(int argc, char** argv) {
  openinfer::base::InitializeLogging(openinfer::base::LogLevel::kWarning);
  // CLI11 and nlohmann/json report failures by throwing.
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    LOG(ERROR) << "tensor-layout failed: " << error.what();
    return 1;
  }
}
