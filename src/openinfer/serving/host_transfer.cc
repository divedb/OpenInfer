#include "openinfer/serving/host_transfer.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <map>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::serving {
namespace {

using disagg::TransferPage;
using engine::testing::FakeCache;

constexpr std::string_view kPrefix = "/dev/shm/openinfer-";

std::string Header(const std::string& id, std::span<const TransferPage> plan) {
  std::string header =
      absl::StrCat("OpenInfer-1 ", id.size(), " ", id, " ", plan.size(), "\n");
  for (const auto& page : plan) {
    absl::StrAppend(&header, page.target, " ", page.length, "\n");
  }
  return header;
}

// The unnamed inode stays alive for an in-flight writer after cancellation.
// A late write can never reach a new reservation, even on slot reuse.
struct Staging {
  Staging() = default;
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;
  Staging(Staging&&) = delete;
  Staging& operator=(Staging&&) = delete;
  std::string path;
  int fd = -1;
  std::vector<TransferPage> plan;
  std::size_t offset = 0;
  ~Staging() {
    if (fd >= 0) {
      unlink(path.c_str());
      close(fd);
    }
  }
};

class HostTransfer final : public scheduler::TransferManager {
 public:
  HostTransfer(std::shared_ptr<FakeCache> cache,
               std::shared_ptr<scheduler::CommandQueue> control)
      : cache_(std::move(cache)), control_(std::move(control)) {}

  [[nodiscard]] const std::string& Endpoint() const override { return name_; }

  absl::Status Reserve(const std::string& id, disagg::Destination& destination,
                       std::uint16_t slot,
                       std::span<const std::size_t> pages) override {
    auto staging = std::make_unique<Staging>();
    OPENINFER_ASSIGN_OR_RETURN(
        staging->plan,
        disagg::PlanTransfers(cache_->arenas, pages,
                              disagg::AttachDestinationRequest{1, destination},
                              destination.layout, slot));
    staging->path = absl::StrCat(kPrefix, "XXXXXX");
    staging->fd = mkostemp(staging->path.data(), O_CLOEXEC);
    if (staging->fd < 0) {
      return absl::UnavailableError("cannot allocate host staging");
    }
    const auto header = Header(id, staging->plan);
    staging->offset = header.size();
    if (write(staging->fd, header.data(), header.size()) !=
        static_cast<ssize_t>(header.size())) {
      return absl::UnavailableError("cannot register host staging");
    }
    destination.mooncake.endpoint = staging->path.substr(kPrefix.size());
    pending_.emplace(id, std::move(staging));
    return absl::OkStatus();
  }

  void Cancel(const std::string& id) override { pending_.erase(id); }

  absl::Status Publish(const disagg::TransferReceipt& receipt) override {
    auto entry = pending_.extract(receipt.request_id);
    if (entry.empty()) {
      return absl::FailedPreconditionError("missing reservation");
    }
    auto& staging = *entry.mapped();
    struct stat info {};
    if (flock(staging.fd, LOCK_SH | LOCK_NB) || fstat(staging.fd, &info) ||
        static_cast<std::uint64_t>(info.st_size) !=
            staging.offset + receipt.transferred_bytes) {
      return absl::DataLossError("transfer incomplete");
    }
    std::size_t offset = staging.offset;
    for (const auto& page : staging.plan) {
      OPENINFER_ASSIGN_OR_RETURN(auto region,
                                 cache_->Region(page.target, page.length));
      if (pread(staging.fd, region.data(), region.size(),
                static_cast<off_t>(offset)) !=
          static_cast<ssize_t>(region.size())) {
        return absl::DataLossError("short host cache read");
      }
      offset += region.size();
    }
    if (offset - staging.offset != receipt.transferred_bytes) {
      return absl::DataLossError("wrong transfer length");
    }
    return absl::OkStatus();
  }

  absl::Status Submit(scheduler::TransferWork& work) override {
    if (work.endpoint.size() != 6 ||
        work.endpoint.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") !=
            std::string::npos) {
      return absl::InvalidArgumentError("invalid host endpoint");
    }
    const auto path = absl::StrCat(kPrefix, work.endpoint);
    const int fd =
        open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
      return absl::UnavailableError("stale host destination");
    }
    const absl::Cleanup cleanup = [fd] { close(fd); };
    const auto header = Header(work.request_id, work.pages);
    struct stat info {};
    if (flock(fd, LOCK_EX | LOCK_NB) || fstat(fd, &info) ||
        !S_ISREG(info.st_mode) || info.st_uid != geteuid() ||
        info.st_nlink != 1 ||
        info.st_size != static_cast<off_t>(header.size())) {
      return absl::FailedPreconditionError(
          "invalid or already written host staging");
    }
    std::string actual(header.size(), '\0');
    if (read(fd, actual.data(), actual.size()) !=
            static_cast<ssize_t>(actual.size()) ||
        actual != header) {
      return absl::FailedPreconditionError("host destination mismatch");
    }
    for (const auto& page : work.pages) {
      OPENINFER_ASSIGN_OR_RETURN(auto region,
                                 cache_->Region(page.source, page.length));
      if (write(fd, region.data(), region.size()) !=
          static_cast<ssize_t>(region.size())) {
        return absl::DataLossError("short host cache write");
      }
    }
    if (flock(fd, LOCK_UN)) {
      return absl::DataLossError("failed to publish host cache");
    }
    OPENINFER_RETURN_IF_ERROR(control_->TrySend(
        scheduler::KvTransferFinishedCommand{work.request_id, work.receipt}));
    work.reply.Send(work.receipt);
    return absl::OkStatus();
  }

 private:
  const std::string name_ = "host";
  std::shared_ptr<FakeCache> cache_;
  std::shared_ptr<scheduler::CommandQueue> control_;
  std::map<std::string, std::unique_ptr<Staging>> pending_;
};

}  // namespace

absl::StatusOr<scheduler::DisaggConfig> PrepareHostTransfer(
    engine::testing::FakeExecutor& executor, const config::ModelConfig& config,
    std::size_t tp, std::size_t pp, const std::string& checkpoint,
    std::shared_ptr<scheduler::CommandQueue> control) {
  const auto& options = executor.options();
  if (!options.cache) {
    return absl::InvalidArgumentError("missing fake cache");
  }
  OPENINFER_ASSIGN_OR_RETURN(auto stages, engine::QwenStages(config, tp, pp));
  OPENINFER_RETURN_IF_ERROR(
      options.cache->Allocate(stages, tp, options.page_cnt, options.max_slots));
  OPENINFER_ASSIGN_OR_RETURN(
      auto layout, disagg::QwenCacheLayout(config, options.cache->arenas, tp,
                                           pp, checkpoint));
  return scheduler::DisaggConfig{
      std::move(layout), options.cache->arenas,
      std::make_unique<HostTransfer>(options.cache, std::move(control))};
}

}  // namespace openinfer::serving
