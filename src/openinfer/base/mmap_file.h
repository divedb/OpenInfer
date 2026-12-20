#ifndef OPENINFER_BASE_MMAP_FILE_H_
#define OPENINFER_BASE_MMAP_FILE_H_

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace openinfer::base {

/// \brief A whole file mapped into memory, read-only.
///
/// `Open` maps the file the way the reference's `memmap2` does: `PROT_READ`
/// with `MAP_SHARED`, from offset 0 to the end of the file, so reads are
/// served from the page cache and nothing is copied when the file is opened.
/// The descriptor is closed as soon as the mapping exists; the mapping does
/// not need it.
///
/// Move-only. A moved-from object holds no mapping: an empty span, nothing to
/// release.
///
/// The bytes never change, so any number of threads may read `data()` at the
/// same time. The last reader has to be done before the object is destroyed,
/// and whatever keeps the pages in memory, a page lock for instance, has to
/// be released first. Modifying the file while it is mapped is undefined.
class MmapFile {
 public:
  /// \brief The name of the thread that releases a mapping in the
  /// background, as thread tools and `/proc` show it.
  static constexpr std::string_view kUnmapThreadName = "openinfer-unmap";

  /// \brief Settings that do not change which bytes are mapped.
  struct Options {
    /// Asks for transparent huge pages with `madvise(MADV_HUGEPAGE)`. It is
    /// advice: a kernel that refuses it leaves the mapping as it is, and a
    /// warning is logged. Off by default, which is what the reference gets:
    /// `memmap2` applies `huge` to anonymous mappings only, so its file
    /// mappings carry no advice.
    bool huge_pages = false;

    /// Releases the memory on a detached thread, so destruction returns at
    /// once: `munmap` is slow for a multi-gigabyte shard. On by default, as
    /// in the reference. The mapping outlives the object for a moment, which
    /// is harmless because no reader may outlive it.
    bool background_unmap = true;
  };

  /// \brief Maps the whole file at `path` with the default options.
  ///
  /// \param path The file to map.
  /// \return    See the overload below.
  static absl::StatusOr<MmapFile> Open(std::string_view path);

  /// \brief Maps the whole file at `path`.
  ///
  /// An empty file maps to an empty span. With `huge_pages`, a refused advice
  /// keeps the mapping.
  ///
  /// \param path    The file to map.
  /// \param options See `Options`.
  /// \return        The mapping, or the OS error as a status with Abseil's
  ///                errno mapping: `NotFound` when there is no file at
  ///                `path`, `PermissionDenied` when it cannot be opened,
  ///                `ResourceExhausted` when a limit of the process is hit,
  ///                `InvalidArgument` or `FailedPrecondition` when `path` is
  ///                not a mappable file, `Internal` for anything else. The
  ///                message names `path` and the OS error.
  static absl::StatusOr<MmapFile> Open(std::string_view path,
                                       const Options& options);

  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  ~MmapFile();

  /// \brief Returns the file's bytes.
  ///
  /// Valid until the object is destroyed.
  ///
  /// \return The mapped bytes; empty for an empty file or a moved-from
  ///         object.
  [[nodiscard]] absl::Span<const std::byte> data() const {
    return absl::MakeConstSpan(data_, size_);
  }

  /// \brief Returns the file's size in bytes.
  ///
  /// \return The size of the mapped file.
  [[nodiscard]] std::size_t size() const { return size_; }

 private:
  MmapFile(std::byte* data, std::size_t size, std::size_t map_size,
           bool background_unmap);

  // Releases the mapping if this object still holds one.
  void Release();

  // Null when this object holds no mapping.
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  // What munmap gets: the file size, or one byte for an empty file, the
  // shortest mapping mmap accepts.
  std::size_t map_size_ = 0;
  bool background_unmap_ = true;
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_MMAP_FILE_H_
