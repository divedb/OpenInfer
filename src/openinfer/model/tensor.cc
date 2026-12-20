#include "openinfer/model/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::model {

Shard::~Shard() {
  // Unlock before the mapping goes away; the member order does the same,
  // this makes it explicit.
  const absl::MutexLock lock(mu_);
  page_lock_.reset();
}

absl::Status Shard::EnsurePageLocked(const PageLockFn& lock) const {
  const absl::MutexLock guard(mu_);
  if (page_lock_ != nullptr) {
    return absl::OkStatus();
  }
  auto locked = lock(data());
  if (!locked.ok()) {
    return base::WithContext(std::move(locked).status(),
                             "failed to page lock tensor shard ", path_);
  }
  page_lock_ = *std::move(locked);
  return absl::OkStatus();
}

bool Shard::IsPageLocked() const {
  const absl::MutexLock guard(mu_);
  return page_lock_ != nullptr;
}

absl::Status Tensor::CheckElementType(config::DType wanted,
                                      std::size_t alignment) const {
  OPENINFER_ASSIGN_OR_RETURN(const config::DType actual, ToDType(dtype_));
  if (actual != wanted) {
    return absl::InvalidArgumentError(absl::StrCat(
        "expecting tensor of type ", config::DTypeDebugName(wanted),
        " but found tensor of type ", config::DTypeDebugName(actual)));
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  if (reinterpret_cast<std::uintptr_t>(data_.data()) % alignment != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("tensor ", name_, " is not aligned to ", alignment,
                     " bytes in ", shard_->path()));
  }
  return absl::OkStatus();
}

}  // namespace openinfer::model
