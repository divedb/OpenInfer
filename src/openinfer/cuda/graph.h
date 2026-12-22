#ifndef OPENINFER_CUDA_GRAPH_H_
#define OPENINFER_CUDA_GRAPH_H_

#include <cuda.h>

#include <memory>
#include <span>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/context.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

class CapturedGraph;
class ExecutableGraph;
class GraphCapture;

/// \brief A stream dedicated to capturing a CUDA graph.
///
/// `BeginCapture` starts the capture; issue the work; `EndCapture` returns
/// the captured graph. Call the pair once per capture.
class GraphCapture {
 public:
  /// \brief Takes over `stream` as a capture stream.
  explicit GraphCapture(Stream stream) : capturing_stream_(std::move(stream)) {}

  GraphCapture(const GraphCapture&) = delete;
  GraphCapture& operator=(const GraphCapture&) = delete;

  /// \brief Takes over the capture; `other` is left empty.
  GraphCapture(GraphCapture&& other) noexcept = default;
  GraphCapture& operator=(GraphCapture&& other) noexcept = default;

  /// \brief Begins capturing work issued to the capture stream.
  ///
  /// \return The stream to issue the captured work on. A failure to begin
  ///         surfaces in `EndCapture`: the driver rejects ending a
  ///         capture that never began.
  [[nodiscard]] const Stream& BeginCapture(
      CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) const;

  /// \brief Ends the capture and returns the captured graph.
  ///
  /// \return The graph, or `Internal` when the capture is invalid (forked
  ///         streams that never rejoined, among them).
  [[nodiscard]] absl::StatusOr<CapturedGraph> EndCapture();

  /// \brief Returns the capture stream.
  [[nodiscard]] const Stream& stream() const { return capturing_stream_; }

 private:
  Stream capturing_stream_;
};

/// \brief A captured CUDA graph, before instantiation.
class CapturedGraph {
 public:
  CapturedGraph() = default;

  /// \brief Wraps a raw `CUgraph` produced by ending a capture.
  [[nodiscard]] static CapturedGraph FromRaw(
      CUgraph graph, std::shared_ptr<internal::Context> context);

  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;

  /// \brief Takes over the graph; `other` is left empty.
  CapturedGraph(CapturedGraph&& other) noexcept;
  CapturedGraph& operator=(CapturedGraph&& other) noexcept;
  ~CapturedGraph();

  /// \brief Builds one parent graph whose children have no dependencies
  /// and may execute in parallel.
  ///
  /// CUDA copies each child into the parent node.
  ///
  /// \param children One or more captured graphs.
  ///
  /// \return The parent graph.
  [[nodiscard]] static absl::StatusOr<CapturedGraph> ParallelChildren(
      std::span<const CapturedGraph> children);

  /// \brief Instantiates the graph for execution.
  [[nodiscard]] absl::StatusOr<ExecutableGraph> Instantiate() const;

  /// \brief Updates `executable` from this graph in place.
  ///
  /// \param executable An instantiated graph to refresh with this
  ///                   graph's nodes.
  [[nodiscard]] absl::Status Update(ExecutableGraph& executable) const;

  /// \brief Returns the raw graph handle.
  [[nodiscard]] CUgraph handle() const { return graph_; }

 private:
  friend class ExecutableGraph;

  void Destroy();

  CUgraph graph_ = nullptr;
  std::shared_ptr<internal::Context> context_;
};

/// \brief An instantiated CUDA graph, ready for repeated launches.
class ExecutableGraph {
 public:
  ExecutableGraph() = default;

  ExecutableGraph(const ExecutableGraph&) = delete;
  ExecutableGraph& operator=(const ExecutableGraph&) = delete;

  /// \brief Takes over the instance; `other` is left empty.
  ExecutableGraph(ExecutableGraph&& other) noexcept;
  ExecutableGraph& operator=(ExecutableGraph&& other) noexcept;
  ~ExecutableGraph();

  /// \brief Launches the graph on `stream`.
  [[nodiscard]] absl::Status Launch(const Stream& stream) const;

  /// \brief Returns the raw executable-graph handle.
  [[nodiscard]] CUgraphExec handle() const { return instance_; }

 private:
  friend class CapturedGraph;

  ExecutableGraph(CUgraphExec instance,
                  std::shared_ptr<internal::Context> context)
      : instance_(instance), context_(std::move(context)) {}

  void Destroy();

  CUgraphExec instance_ = nullptr;
  std::shared_ptr<internal::Context> context_;
};

inline CapturedGraph CapturedGraph::FromRaw(
    CUgraph graph, std::shared_ptr<internal::Context> context) {
  CapturedGraph captured;
  captured.graph_ = graph;
  captured.context_ = std::move(context);
  return captured;
}

inline CapturedGraph::CapturedGraph(CapturedGraph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      context_(std::move(other.context_)) {}

inline CapturedGraph& CapturedGraph::operator=(CapturedGraph&& other) noexcept {
  if (this != &other) {
    Destroy();
    graph_ = std::exchange(other.graph_, nullptr);
    context_ = std::move(other.context_);
  }
  return *this;
}

inline CapturedGraph::~CapturedGraph() { Destroy(); }

inline void CapturedGraph::Destroy() {
  if (graph_ != nullptr && context_ != nullptr && context_->SetCurrent().ok()) {
    const absl::Status destroy =
        internal::CuStatus(cuGraphDestroy(graph_), "cuGraphDestroy");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
  }
  graph_ = nullptr;
}

inline absl::StatusOr<CapturedGraph> CapturedGraph::ParallelChildren(
    std::span<const CapturedGraph> children) {
  CHECK(!children.empty()) << "parent graph requires a child";
  OPENINFER_RETURN_IF_ERROR(children.front().context_->SetCurrent());
  CUgraph parent = nullptr;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuGraphCreate(&parent, 0), "cuGraphCreate"));
  CapturedGraph result =
      CapturedGraph::FromRaw(parent, children.front().context_);
  for (const CapturedGraph& child : children) {
    CUgraphNode node = nullptr;
    const absl::Status add =
        internal::CuStatus(cuGraphAddChildGraphNode(&node, result.graph_,
                                                    nullptr, 0, child.graph_),
                           "cuGraphAddChildGraphNode");
    if (!add.ok()) {
      result.Destroy();
      return add;
    }
  }
  return result;
}

inline absl::StatusOr<ExecutableGraph> CapturedGraph::Instantiate() const {
  OPENINFER_RETURN_IF_ERROR(context_->SetCurrent());
  CUgraphExec instance = nullptr;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuGraphInstantiateWithFlags(&instance, graph_, 0),
                         "cuGraphInstantiateWithFlags"));
  return ExecutableGraph(instance, context_);
}

inline absl::Status CapturedGraph::Update(ExecutableGraph& executable) const {
  OPENINFER_RETURN_IF_ERROR(context_->SetCurrent());
  return internal::CuStatus(
      cuGraphExecUpdate_v2(executable.instance_, graph_, nullptr),
      "cuGraphExecUpdate");
}

inline ExecutableGraph::ExecutableGraph(ExecutableGraph&& other) noexcept
    : instance_(std::exchange(other.instance_, nullptr)),
      context_(std::move(other.context_)) {}

inline ExecutableGraph& ExecutableGraph::operator=(
    ExecutableGraph&& other) noexcept {
  if (this != &other) {
    Destroy();
    instance_ = std::exchange(other.instance_, nullptr);
    context_ = std::move(other.context_);
  }
  return *this;
}

inline ExecutableGraph::~ExecutableGraph() { Destroy(); }

inline void ExecutableGraph::Destroy() {
  if (instance_ != nullptr && context_ != nullptr &&
      context_->SetCurrent().ok()) {
    const absl::Status destroy =
        internal::CuStatus(cuGraphExecDestroy(instance_), "cuGraphExecDestroy");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
  }
  instance_ = nullptr;
}

inline absl::Status ExecutableGraph::Launch(const Stream& stream) const {
  OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());
  return internal::CuStatus(cuGraphLaunch(instance_, stream.handle()),
                            "cuGraphLaunch");
}

inline const Stream& GraphCapture::BeginCapture(
    CUstreamCaptureMode mode) const {
  // A capture-stream failure surfaces in EndCapture: the driver rejects
  // ending a capture that never began.
  const absl::Status begin = capturing_stream_.BeginCapture(mode);
  if (!begin.ok()) {
    LOG(ERROR) << begin;
  }
  return capturing_stream_;
}

inline absl::StatusOr<CapturedGraph> GraphCapture::EndCapture() {
  return capturing_stream_.EndCapture();
}

// Defined here: CapturedGraph is complete only in this header.
inline absl::StatusOr<CapturedGraph> Stream::EndCapture() const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  CUgraph graph = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuStreamEndCapture(handle(), &graph), "cuStreamEndCapture"));
  return CapturedGraph::FromRaw(graph, context());
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_GRAPH_H_
