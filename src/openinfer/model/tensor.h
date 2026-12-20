#ifndef OPENINFER_MODEL_TENSOR_H_
#define OPENINFER_MODEL_TENSOR_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "openinfer/base/mmap_file.h"
#include "openinfer/config/dtype.h"
#include "openinfer/model/dtype.h"

namespace openinfer::model {

/// \brief Keeps a shard's pages locked while it lives.
///
/// Implemented by the caller of `Tensor::EnsurePageLocked` (the CUDA layer
/// registers host memory), so `model` stays free of CUDA. Destroying it
/// unlocks.
class PageLock {
 public:
  virtual ~PageLock() = default;
};

/// \brief Locks a whole shard mapping; called at most once per shard.
using PageLockFn = std::function<absl::StatusOr<std::unique_ptr<PageLock>>(
    absl::Span<const std::byte>)>;

/// \brief One mapped safetensors file, shared by its tensors.
///
/// Created by `OpenSafetensorsFile`; the last `Tensor` referring to it
/// releases it. On destruction the page lock, if any, is released before the
/// mapping, and the mapping is released on a background thread unless the
/// options said otherwise. Thread-safe: the bytes are immutable and the page
/// lock is installed under a mutex.
class Shard {
 public:
  Shard(std::string path, base::MmapFile file)
      : path_(std::move(path)), file_(std::move(file)) {}
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;
  ~Shard();

  /// \brief Returns the path the shard was opened from.
  ///
  /// \return The path.
  [[nodiscard]] const std::string& path() const { return path_; }

  /// \brief Returns the whole file.
  ///
  /// \return The mapped bytes, valid while the shard lives.
  [[nodiscard]] absl::Span<const std::byte> data() const {
    return file_.data();
  }

  /// \brief Locks the whole mapping once.
  ///
  /// Individual tensors need not start on a page boundary, so the reference
  /// locks the page-aligned mapping instead; later calls are no-ops.
  ///
  /// \param lock Called with the whole file if no lock is held yet.
  /// \return OK, or the callback's error with the shard path as context.
  absl::Status EnsurePageLocked(const PageLockFn& lock) const;

  /// \brief Tells whether a page lock is held.
  ///
  /// \return True after a successful `EnsurePageLocked`.
  [[nodiscard]] bool IsPageLocked() const;

 private:
  std::string path_;
  base::MmapFile file_;
  mutable absl::Mutex mu_;
  // Declared after the mapping so that it is released first.
  mutable std::unique_ptr<PageLock> page_lock_ ABSL_GUARDED_BY(mu_);
};

/// \brief A named view of one tensor in a mapped shard.
///
/// Copyable; copies share the shard, which stays mapped while any of them
/// lives. Safe to read from any number of threads.
class Tensor {
 public:
  /// \brief Creates a view; `data` must lie inside `shard`'s bytes.
  ///
  /// \param name  The tensor name.
  /// \param dtype The file dtype.
  /// \param shape The dimensions, outermost first.
  /// \param data  The tensor's bytes.
  /// \param shard The owner of `data`.
  Tensor(std::string name, SafetensorsDtype dtype,
         std::vector<std::size_t> shape, absl::Span<const std::byte> data,
         std::shared_ptr<const Shard> shard)
      : name_(std::move(name)),
        dtype_(dtype),
        shape_(std::move(shape)),
        data_(data),
        shard_(std::move(shard)) {}

  [[nodiscard]] const std::string& name() const { return name_; }
  [[nodiscard]] SafetensorsDtype dtype() const { return dtype_; }
  [[nodiscard]] const std::vector<std::size_t>& shape() const { return shape_; }
  [[nodiscard]] std::size_t byte_size() const { return data_.size(); }

  /// \brief Returns the raw bytes, whatever the dtype.
  ///
  /// \return The tensor's bytes, valid while this view or a copy lives.
  [[nodiscard]] absl::Span<const std::byte> bytes() const { return data_; }

  /// \brief Returns the shard holding the bytes.
  ///
  /// \return The shared shard.
  [[nodiscard]] const std::shared_ptr<const Shard>& shard() const {
    return shard_;
  }

  /// \brief Returns the elements as `T`.
  ///
  /// \return The elements; `InvalidArgument` when the file dtype has no
  ///         engine counterpart, differs from `T`'s
  ///         (`expecting tensor of type Float32 but found tensor of type
  ///         Bfloat16`), or the bytes are not aligned for `T`.
  template <typename T>
  absl::StatusOr<absl::Span<const T>> Data() const;

  /// \brief Page-locks the whole shard once; see `Shard::EnsurePageLocked`.
  ///
  /// \param lock The locking callback.
  /// \return OK or the callback's error.
  absl::Status EnsurePageLocked(const PageLockFn& lock) const {
    return shard_->EnsurePageLocked(lock);
  }

 private:
  // Checks the dtype and alignment for an element type.
  absl::Status CheckElementType(config::DType wanted,
                                std::size_t alignment) const;

  std::string name_;
  SafetensorsDtype dtype_;
  std::vector<std::size_t> shape_;
  absl::Span<const std::byte> data_;
  std::shared_ptr<const Shard> shard_;
};

template <typename T>
absl::StatusOr<absl::Span<const T>> Tensor::Data() const {
  if (absl::Status status = CheckElementType(DTypeOf<T>::kValue, alignof(T));
      !status.ok()) {
    return status;
  }
  // The checks above guarantee an aligned run of whole elements of type T
  // in memory nobody writes.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return absl::MakeConstSpan(reinterpret_cast<const T*>(data_.data()),
                             data_.size() / sizeof(T));
}

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_TENSOR_H_
