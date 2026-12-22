#ifndef OPENINFER_RUNTIME_CUDA_CONTEXT_H_
#define OPENINFER_RUNTIME_CUDA_CONTEXT_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/stream.h"
#ifdef OPENINFER_HAVE_NCCL
#include "openinfer/cuda/nccl.h"
#endif
#include "openinfer/kernels/peer_allreduce.h"
#include "openinfer/runtime/work_stream_set.h"

namespace openinfer::runtime {

/// \brief One GPU's execution context: the device, the work streams and
/// the batch-lifecycle events, before any tensors or kernels attach.
///
/// The typed layers (compute tensors, kernels) move the core into their
/// context as their milestones land; `CudaContext<T, K>` below is that
/// typed context.
class CudaContextCore {
 public:
  /// \brief Opens device `ordinal` and creates the streams and events.
  ///
  /// \param ordinal The device ordinal.
  ///
  /// \return The context, or the first creation failure.
  [[nodiscard]] static absl::StatusOr<CudaContextCore> New(int ordinal);

  CudaContextCore() = default;

  CudaContextCore(const CudaContextCore&) = delete;
  CudaContextCore& operator=(const CudaContextCore&) = delete;

  /// \brief Takes over the context; `other` is left empty.
  CudaContextCore(CudaContextCore&& other) noexcept = default;
  CudaContextCore& operator=(CudaContextCore&& other) noexcept = default;

  /// \brief Returns the context's device.
  [[nodiscard]] const cuda::Device& device() const { return device_; }

  /// \brief Returns the device ordinal.
  [[nodiscard]] int ordinal() const { return device_.ordinal(); }

  /// \brief Makes the device's context current on the calling thread.
  [[nodiscard]] absl::Status SetCurrent() const { return device_.SetCurrent(); }

  /// \brief Synchronises the device.
  [[nodiscard]] absl::Status Sync() const { return device_.Sync(); }

  /// \brief Returns the work streams.
  [[nodiscard]] const WorkStreamSet& work_streams() const {
    return work_streams_;
  }

  /// \brief Returns the main stream (work stream zero).
  [[nodiscard]] const cuda::Stream& main_stream() const {
    return work_streams_[0];
  }

  /// \brief Returns the stream parameters are copied in on.
  [[nodiscard]] const cuda::Stream& param_stream() const {
    return param_stream_;
  }

  /// \brief Returns the stream tokens are copied out on.
  [[nodiscard]] const cuda::Stream& output_stream() const {
    return output_stream_;
  }

  /// \brief Returns the stream hidden state is copied between contexts
  /// on.
  [[nodiscard]] const cuda::Stream& hs_stream() const { return hs_stream_; }

  /// \brief The event signalling the previous batch was merged: params
  /// may be refilled.
  [[nodiscard]] const cuda::Event& ready_for_params() const {
    return ready_for_params_;
  }

  /// \brief The event signalling the parameters are fully copied to the
  /// device.
  [[nodiscard]] const cuda::Event& params_ready() const {
    return params_ready_;
  }

  /// \brief The event signalling the previous batch was copied out.
  [[nodiscard]] const cuda::Event& ready_for_output() const {
    return ready_for_output_;
  }

  /// \brief The event signalling sampling finished.
  [[nodiscard]] const cuda::Event& output_ready() const {
    return output_ready_;
  }

  /// \brief The event signalling a pipeline predecessor may send hidden
  /// state.
  [[nodiscard]] const cuda::Event& ready_for_hs_in() const {
    return ready_for_hs_in_;
  }

  /// \brief The event signalling hidden state from a predecessor arrived.
  [[nodiscard]] const cuda::Event& hs_in_ready() const { return hs_in_ready_; }

  /// \brief The event signalling hidden state for the successor was
  /// buffered.
  [[nodiscard]] const cuda::Event& hs_out_ready() const {
    return hs_out_ready_;
  }

  /// \brief The event signalling the successor may consume the buffered
  /// hidden state.
  [[nodiscard]] const cuda::Event& ready_for_hs_out() const {
    return ready_for_hs_out_;
  }

  /// \brief The event signalling MoE expert routing metadata is ready.
  [[nodiscard]] const cuda::Event& expert_route_ready() const {
    return expert_route_ready_;
  }

 private:
  CudaContextCore(cuda::Device device, WorkStreamSet work_streams,
                  cuda::Stream param_stream, cuda::Stream output_stream,
                  cuda::Stream hs_stream, cuda::Event ready_for_params,
                  cuda::Event params_ready, cuda::Event ready_for_output,
                  cuda::Event output_ready, cuda::Event ready_for_hs_in,
                  cuda::Event hs_in_ready, cuda::Event hs_out_ready,
                  cuda::Event ready_for_hs_out, cuda::Event expert_route_ready)
      : device_(std::move(device)),
        work_streams_(std::move(work_streams)),
        param_stream_(std::move(param_stream)),
        output_stream_(std::move(output_stream)),
        hs_stream_(std::move(hs_stream)),
        ready_for_params_(std::move(ready_for_params)),
        params_ready_(std::move(params_ready)),
        ready_for_output_(std::move(ready_for_output)),
        output_ready_(std::move(output_ready)),
        ready_for_hs_in_(std::move(ready_for_hs_in)),
        hs_in_ready_(std::move(hs_in_ready)),
        hs_out_ready_(std::move(hs_out_ready)),
        ready_for_hs_out_(std::move(ready_for_hs_out)),
        expert_route_ready_(std::move(expert_route_ready)) {}

  cuda::Device device_;
  WorkStreamSet work_streams_;
  cuda::Stream param_stream_;
  cuda::Stream output_stream_;
  cuda::Stream hs_stream_;
  cuda::Event ready_for_params_;
  cuda::Event params_ready_;
  cuda::Event ready_for_output_;
  cuda::Event output_ready_;
  cuda::Event ready_for_hs_in_;
  cuda::Event hs_in_ready_;
  cuda::Event hs_out_ready_;
  cuda::Event ready_for_hs_out_;
  cuda::Event expert_route_ready_;
};

/// \brief The typed per-GPU context: the core plus the attached tensors
/// and kernels.
///
/// The reference moves its `CudaContext<(), ()>` through `with_tensors`
/// and `with_kernels` type states; the port attaches the typed payload
/// when constructing, moving the core in.
///
/// Thread safety: const access only.
template <typename T, typename K>
class CudaContext {
 public:
  /// \brief Attaches `tensors` and `kernels` to a moved-in core.
  CudaContext(CudaContextCore&& core, T tensors, K kernels)
      : core_(std::move(core)),
        tensors_(std::move(tensors)),
        kernels_(std::move(kernels)) {}

  /// \brief Returns the execution core.
  [[nodiscard]] const CudaContextCore& core() const { return core_; }

  /// \brief Returns the attached tensors.
  [[nodiscard]] const T& tensors() const { return tensors_; }

  /// \brief Returns the attached kernels.
  [[nodiscard]] const K& kernels() const { return kernels_; }

  /// \brief Makes the device's context current on the calling thread.
  [[nodiscard]] absl::Status SetCurrent() const { return core_.SetCurrent(); }

 private:
  CudaContextCore core_;
  T tensors_;
  K kernels_;
};

/// \brief A tensor-parallel set of per-GPU contexts.
///
/// One context: the single set. Several: peer access is enabled before
/// any shared allocation, one NCCL communicator per rank is created, and
/// the lazily-built device-side peer-collective cells arrive with the
/// kernel layer.
template <typename T, typename K>
class CudaContextSet {
 public:
  /// \brief Builds the set over `contexts`.
  ///
  /// Peer access is enabled before any shared buffer is allocated: pool
  /// memory allocated pre-enable is not peer-mappable.
  ///
  /// \param contexts One per rank, non-empty; all built on distinct
  ///                 devices.
  ///
  /// \return The set; `FailedPrecondition` when the ranks exceed the
  ///         devices or NCCL is unavailable for a parallel set.
  [[nodiscard]] static absl::StatusOr<CudaContextSet> New(
      std::vector<CudaContext<T, K>> contexts) {
    CHECK(!contexts.empty()) << "a context set needs at least one rank";

    if (contexts.size() == 1) {
#ifdef OPENINFER_HAVE_NCCL
      return CudaContextSet(std::move(contexts), std::nullopt, false);
#else
      return CudaContextSet(std::move(contexts), false);
#endif
    }

#ifndef OPENINFER_HAVE_NCCL
    return absl::FailedPreconditionError(
        "a parallel context set needs NCCL, which this build lacks");
#else
    // Enable peer access BEFORE any shared buffer is allocated: pool
    // memory allocated pre-enable is not peer-mappable.
    std::vector<const cuda::Device*> devices;
    devices.reserve(contexts.size());
    for (const CudaContext<T, K>& context : contexts) {
      devices.push_back(&context.core().device());
    }
    OPENINFER_ASSIGN_OR_RETURN(
        const bool peers,
        kernels::EnablePeers(std::span<const cuda::Device* const>(devices)));

    std::vector<int> ordinals;
    ordinals.reserve(contexts.size());
    for (const CudaContext<T, K>& context : contexts) {
      ordinals.push_back(context.core().ordinal());
    }
    OPENINFER_ASSIGN_OR_RETURN(
        std::vector<cuda::NcclComm> comms,
        cuda::NcclComm::ForOrdinals(std::span<const int>(ordinals)));

    return CudaContextSet(std::move(contexts), std::move(comms), peers);
#endif
  }

  CudaContextSet() = default;

  /// \brief Returns the rank count.
  [[nodiscard]] std::size_t size() const { return contexts_.size(); }

  /// \brief Returns whether the set holds no contexts.
  [[nodiscard]] bool empty() const { return contexts_.empty(); }

  /// \brief Returns context `index`.
  [[nodiscard]] const CudaContext<T, K>& operator[](std::size_t index) const {
    return contexts_[index];
  }

  /// \brief Returns the contexts.
  [[nodiscard]] std::span<const CudaContext<T, K>> contexts() const {
    return contexts_;
  }

#ifdef OPENINFER_HAVE_NCCL
  /// \brief Returns the per-rank NCCL communicators, or nullopt for a
  /// single-rank set.
  [[nodiscard]] const std::optional<std::vector<cuda::NcclComm>>& ncclcomms()
      const {
    return ncclcomms_;
  }
#endif

  /// \brief Returns whether every pair of ranks peers.
  [[nodiscard]] bool peers() const { return peers_; }

  /// \brief Runs `f` once per rank, each on its own thread with its
  /// device current, collecting the results in rank order.
  ///
  /// Single rank: no thread. Every rank runs to completion even when one
  /// fails; the first failure is returned.
  ///
  /// \param f `(rank, context) -> absl::StatusOr<R>`; must not touch
  ///        non-thread-safe shared state — hoist reads out first.
  ///
  /// \return The results in rank order, or the first failure.
  template <typename F>
    requires std::invocable<F, std::size_t, const CudaContext<T, K>&>
  [[nodiscard]] absl::StatusOr<std::vector<typename std::invoke_result_t<
      F, std::size_t, const CudaContext<T, K>&>::value_type>>
  TryParMap(F f) const {
    using Call = std::invoke_result_t<F, std::size_t, const CudaContext<T, K>&>;
    using R = typename Call::value_type;

    if (contexts_.size() == 1) {
      OPENINFER_RETURN_IF_ERROR(contexts_[0].SetCurrent());
      Call result = f(0, contexts_[0]);
      OPENINFER_RETURN_IF_ERROR(result.status());
      std::vector<R> values;
      values.emplace_back(std::move(*result));
      return values;
    }

    std::vector<std::optional<R>> results(contexts_.size());
    std::mutex failure_mutex;
    std::optional<absl::Status> failure;

    std::vector<std::jthread> threads;
    threads.reserve(contexts_.size());
    for (std::size_t rank = 0; rank < contexts_.size(); ++rank) {
      threads.emplace_back(
          [this, &f, &results, &failure_mutex, &failure, rank] {
            const absl::Status current = contexts_[rank].SetCurrent();
            if (!current.ok()) {
              const std::lock_guard<std::mutex> lock(failure_mutex);
              if (!failure.has_value()) {
                failure = current;
              }
              return;
            }
            Call result = f(rank, contexts_[rank]);
            if (result.ok()) {
              results[rank].emplace(std::move(*result));
            } else {
              const std::lock_guard<std::mutex> lock(failure_mutex);
              if (!failure.has_value()) {
                failure = std::move(result).status();
              }
            }
          });
    }
    // Joining every thread keeps the "all ranks complete" guarantee of
    // the reference's scoped threads.
    for (std::jthread& thread : threads) {
      thread.join();
    }

    if (failure.has_value()) {
      return *failure;
    }
    std::vector<R> collected;
    collected.reserve(results.size());
    for (std::optional<R>& result : results) {
      collected.push_back(std::move(*result));
    }
    return collected;
  }

 private:
  CudaContextSet(std::vector<CudaContext<T, K>> contexts,
#ifdef OPENINFER_HAVE_NCCL
                 std::optional<std::vector<cuda::NcclComm>> ncclcomms,
#endif
                 bool peers)
      : contexts_(std::move(contexts)),
#ifdef OPENINFER_HAVE_NCCL
        ncclcomms_(std::move(ncclcomms)),
#endif
        peers_(peers) {
  }

  std::vector<CudaContext<T, K>> contexts_;
#ifdef OPENINFER_HAVE_NCCL
  std::optional<std::vector<cuda::NcclComm>> ncclcomms_;
#endif
  bool peers_ = false;
};

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_CUDA_CONTEXT_H_
