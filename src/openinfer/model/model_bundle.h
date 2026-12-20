#ifndef OPENINFER_MODEL_MODEL_BUNDLE_H_
#define OPENINFER_MODEL_MODEL_BUNDLE_H_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "openinfer/base/mmap_file.h"
#include "openinfer/config/model_config.h"
#include "openinfer/model/tensor.h"

namespace openinfer::model {

/// \brief A model directory: config, tokenizer location, chat template and
/// every weight tensor, mapped without copying.
///
/// `Open` scans the directory as the reference's `ModelBundle::open` does:
/// `config.json`, `tokenizer.json`, `tokenizer_config.json` (its
/// `chat_template` string, ignored silently when absent or malformed),
/// `chat_template.jinja` and every `*.safetensors` file, the shards opened
/// on one thread each. Differences, all deterministic where the reference
/// depends on directory order: `chat_template.jinja` wins over
/// `tokenizer_config.json` (both present logs the reference's warning), a
/// tensor name in two shards is an error, and the tokenizer is only located
/// here, not loaded. For Qwen models the `eos_token_id` of
/// `generation_config.json` is merged into the config, because their chat
/// turns end with a token the config does not list.
///
/// Move-only. Read-only after `Open` except `config_mut()`, so concurrent
/// reads are safe. Tensors returned by value keep their shards mapped after
/// the bundle is gone.
class ModelBundle {
 public:
  /// \brief How shards are mapped.
  struct Options {
    base::MmapFile::Options mmap;
  };

  /// \brief Opens the bundle in directory `path` with default options.
  ///
  /// \param path The model directory.
  /// \return See the overload.
  static absl::StatusOr<ModelBundle> Open(std::string_view path);

  /// \brief Opens the bundle in directory `path`.
  ///
  /// \param path    The model directory.
  /// \param options Shard mapping options.
  /// \return The bundle; `NotFound` (`missing configuration file
  ///         config.json`, `tokenizer.json` or `*.safetensors`, checked in
  ///         that order); or the first config, shard or directory error,
  ///         naming the file.
  static absl::StatusOr<ModelBundle> Open(std::string_view path,
                                          const Options& options);

  ModelBundle(ModelBundle&&) = default;
  ModelBundle& operator=(ModelBundle&&) = default;
  ModelBundle(const ModelBundle&) = delete;
  ModelBundle& operator=(const ModelBundle&) = delete;
  ~ModelBundle() = default;

  [[nodiscard]] const config::ModelConfig& config() const { return config_; }

  /// \brief Returns the config for startup overrides such as
  /// `max_position_embeddings`; not for use once the engine runs.
  ///
  /// \return The mutable config.
  config::ModelConfig& config_mut() { return config_; }

  /// \brief Returns every tensor by name.
  ///
  /// \return The tensor map.
  [[nodiscard]] const absl::flat_hash_map<std::string, Tensor>& tensors()
      const {
    return tensors_;
  }

  /// \brief Returns the tensor names in byte order.
  ///
  /// \return Sorted names.
  [[nodiscard]] std::vector<std::string> SortedTensorNames() const;

  /// \brief Returns the path of `tokenizer.json`.
  ///
  /// \return The file path.
  [[nodiscard]] const std::string& tokenizer_path() const {
    return tokenizer_path_;
  }

  /// \brief Returns the bundle's chat template.
  ///
  /// \return The template text, or nullopt when the bundle has none (the
  ///         reference panics on that when asked).
  [[nodiscard]] const std::optional<std::string>& chat_template() const {
    return chat_template_;
  }

  /// \brief Returns a tensor after checking its shape.
  ///
  /// \param name  The tensor name.
  /// \param shape The expected dimensions.
  /// \return A copy of the view; `NotFound` (`tensor x not found in
  ///         directory`) or `InvalidArgument` (`expecting tensor of shape
  ///         [2, 2] but found tensor of shape [2, 3]`, actual shape first as
  ///         in the reference).
  absl::StatusOr<Tensor> GetCheckedTensor(
      std::string_view name, absl::Span<const std::size_t> shape) const;

  /// \brief Returns the total bytes of all tensors.
  ///
  /// \return The sum of the tensor byte sizes.
  [[nodiscard]] std::size_t size() const;

 private:
  ModelBundle() = default;

  config::ModelConfig config_;
  std::string tokenizer_path_;
  std::optional<std::string> chat_template_;
  absl::flat_hash_map<std::string, Tensor> tensors_;
};

/// \brief Formats a shape as the reference's Debug output (`[2, 3]`).
///
/// \param shape The dimensions.
/// \return The bracketed, comma-separated list.
[[nodiscard]] std::string ShapeString(absl::Span<const std::size_t> shape);

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_MODEL_BUNDLE_H_
