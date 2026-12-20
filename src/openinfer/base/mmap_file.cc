#include "openinfer/base/mmap_file.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/logging.h"

namespace openinfer::base {
namespace {

// "<action> <path>: <OS message>" with the status code Abseil gives the
// errno. An errno without one is reported as Internal, the project's code for
// a failure that is nobody's input.
absl::Status OsError(int error, std::string_view action,
                     std::string_view path) {
  absl::Status status = absl::ErrnoToStatus(error, absl::StrCat(action, path));
  if (status.code() == absl::StatusCode::kUnknown) {
    return absl::InternalError(std::move(status).message());
  }
  return status;
}

// Closes the descriptor on every path out of Open.
class Fd {
 public:
  explicit Fd(int fd) : fd_(fd) {}
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd(Fd&&) = delete;
  Fd& operator=(Fd&&) = delete;
  ~Fd() {
    if (fd_ >= 0) {
      close(fd_);
    }
  }

  [[nodiscard]] int get() const { return fd_; }

 private:
  int fd_;
};

void Unmap(std::byte* address, std::size_t length) {
  // munmap cannot fail on the address and length mmap returned.
  munmap(address, length);
}

bool AdviseHugePages(std::byte* address, std::size_t length) {
  return madvise(address, length, MADV_HUGEPAGE) == 0;
}

}  // namespace

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      map_size_(std::exchange(other.map_size_, 0)),
      background_unmap_(other.background_unmap_) {}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this != &other) {
    Release();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    map_size_ = std::exchange(other.map_size_, 0);
    background_unmap_ = other.background_unmap_;
  }
  return *this;
}

MmapFile::~MmapFile() { Release(); }

absl::StatusOr<MmapFile> MmapFile::Open(std::string_view path) {
  return Open(path, Options());
}

absl::StatusOr<MmapFile> MmapFile::Open(std::string_view path,
                                        const Options& options) {
  // open needs a NUL-terminated path.
  // open takes its optional mode argument as a vararg.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  const int raw_fd = open(std::string(path).c_str(), O_RDONLY | O_CLOEXEC);
  if (raw_fd < 0) {
    return OsError(errno, "opening ", path);
  }
  const Fd fd(raw_fd);

  struct stat info {};
  if (fstat(fd.get(), &info) != 0) {
    return OsError(errno, "reading the size of ", path);
  }
  const auto size = static_cast<std::size_t>(info.st_size);

  // mmap rejects a zero length, so an empty file gets the shortest mapping it
  // accepts. Nothing reads past the file's size.
  const std::size_t map_size = std::max(size, std::size_t{1});
  void* address = mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd.get(), 0);
  if (address == MAP_FAILED) {
    return OsError(errno, "mapping ", path);
  }

  if (options.huge_pages &&
      !AdviseHugePages(static_cast<std::byte*>(address), map_size)) {
    // The errno goes first, before anything else can change it.
    const int error = errno;
    const std::string reason(
        absl::ErrnoToStatus(error,
                            absl::StrCat("huge pages refused for ", path))
            .message());
    LOG(WARNING) << reason << "; the mapping stays on base pages";
  }

  return MmapFile(static_cast<std::byte*>(address), size, map_size,
                  options.background_unmap);
}

MmapFile::MmapFile(std::byte* data, std::size_t size, std::size_t map_size,
                   bool background_unmap)
    : data_(data),
      size_(size),
      map_size_(map_size),
      background_unmap_(background_unmap) {}

void MmapFile::Release() {
  if (data_ == nullptr) {
    return;
  }
  std::byte* address = data_;
  const std::size_t length = map_size_;
  data_ = nullptr;
  size_ = 0;
  map_size_ = 0;

  if (!background_unmap_) {
    Unmap(address, length);
    return;
  }

  try {
    std::thread unmapper(Unmap, address, length);
    // The name is for diagnostics only, so its failure is not worth a
    // report: the thread may even have finished already.
    static_cast<void>(
        pthread_setname_np(unmapper.native_handle(), kUnmapThreadName.data()));
    unmapper.detach();
  } catch (const std::system_error& error) {
    // No thread could be started. The reference panics here; unmapping on
    // this thread is the same result, only slower.
    LOG(WARNING) << "cannot start a thread to unmap; unmapping on this thread"
                 << ": " << error.what();
    Unmap(address, length);
  }
}

}  // namespace openinfer::base
