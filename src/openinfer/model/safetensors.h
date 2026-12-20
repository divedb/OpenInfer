#ifndef OPENINFER_MODEL_SAFETENSORS_H_
#define OPENINFER_MODEL_SAFETENSORS_H_

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "openinfer/base/mmap_file.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/tensor.h"

namespace openinfer::model {

/// \brief One tensor entry of a safetensors header.
struct TensorEntry {
  std::string name;
  SafetensorsDtype dtype = SafetensorsDtype::kU8;
  std::vector<std::size_t> shape;
  /// Byte range relative to the start of the data section.
  std::size_t begin = 0;
  std::size_t end = 0;
};

/// \brief A validated safetensors header.
struct SafetensorsHeader {
  /// Length of the JSON header, the value of the 8-byte prefix.
  std::size_t header_size = 0;
  /// Every tensor, ordered by data offsets. `__metadata__` is not kept.
  std::vector<TensorEntry> tensors;

  /// \brief Returns where the data section starts in the file.
  ///
  /// \return `8 + header_size`.
  [[nodiscard]] std::size_t data_offset() const { return 8 + header_size; }
};

/// \brief Parses and validates a whole safetensors file.
///
/// Applies the checks of the reference's `safetensors` 0.6.0 crate in its
/// order: an 8-byte little-endian length, a header of at most 100 MB that
/// fits the buffer and is UTF-8 JSON, an object of tensor entries
/// (`dtype`, `shape`, `data_offsets`; unknown keys ignored) plus an optional
/// string map `__metadata__`, offsets that tile the data section from 0
/// without gaps or overlaps, byte ranges equal to shape times element size,
/// and a data section that ends exactly at the end of the buffer.
///
/// \param file The whole file.
/// \return The header, or `InvalidArgument` with the crate's message
///         (`safetensors error: invalid offset for tensor \`x\``).
absl::StatusOr<SafetensorsHeader> ParseSafetensorsHeader(
    absl::Span<const std::byte> file);

/// \brief Maps a safetensors file and returns a view of each tensor.
///
/// \param path    The file.
/// \param options Mapping options (background unmapping, huge-page advice).
/// \return The tensors in offset order, all sharing one `Shard`; a mapping
///         error or a header error, each naming `path`.
absl::StatusOr<std::vector<Tensor>> OpenSafetensorsFile(
    std::string_view path, const base::MmapFile::Options& options = {});

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_SAFETENSORS_H_
