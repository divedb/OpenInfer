#ifndef OPENINFER_SERVING_INFERENCE_HANDLER_H_
#define OPENINFER_SERVING_INFERENCE_HANDLER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "async_simple/coro/Lazy.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/chat/chat_template.h"
#include "openinfer/chat/prompt.h"
#include "openinfer/config/runtime_options.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/serving/coro_http.h"
#include "openinfer/serving/response_format.h"
#include "openinfer/serving/schema.h"
#include "openinfer/tokenizer/hf_tokenizer.h"
#include "openinfer/tokenizer/stream_decoder.h"

namespace openinfer::serving {

/// \brief One inference endpoint: the port of the reference's
/// `InfireService` (FR-S1..S10).
///
/// One instance serves every connection. The tokenizers and the chat
/// template are shared immutably (the prompt-side tokenizer must have its
/// special-token extraction off, the decode-side one on, before it is
/// shared). Admission goes through the scheduler's bounded command queue:
/// a handler whose send parks for capacity keeps its connection waiting,
/// never rejecting (FR-S9).
///
/// A disconnect while waiting for tokens or writing events closes the
/// response receiver. The scheduler removes the task on its next visit.
///
/// Thread safety: `HandleRequest` runs on the HTTP server's IO threads,
/// one coroutine per request; the shared state below is guarded.
class InferenceHandler {
 public:
  /// \brief The immutable serving setup of every request.
  struct Options {
    /// The decode-side tokenizer (special tokens extracted).
    std::shared_ptr<const tokenizer::HfTokenizer> tokenizer;
    /// The prompt-side tokenizer (special tokens not extracted).
    std::shared_ptr<const tokenizer::HfTokenizer> raw_tokenizer;
    /// The chat template requests render through.
    std::shared_ptr<const chat::ChatTemplate> chat_template;
    /// The context window requests are checked against, if enforced.
    std::optional<std::size_t> max_context_window;
    config::ExecutionRole role = config::ExecutionRole::kStandalone;
    std::shared_ptr<scheduler::CommandQueue> control = nullptr;
    bool bootstrap = false;
  };

  /// \brief Creates the handler.
  ///
  /// \param options  The shared serving setup; every pointer must be set.
  /// \param admission The scheduler admission queue (shared ownership).
  InferenceHandler(Options options,
                   std::shared_ptr<scheduler::CommandQueue> admission);

  InferenceHandler(const InferenceHandler&) = delete;
  InferenceHandler& operator=(const InferenceHandler&) = delete;
  InferenceHandler(InferenceHandler&&) = delete;
  InferenceHandler& operator=(InferenceHandler&&) = delete;
  ~InferenceHandler();

  /// \brief Opens or closes the admission gate for new requests.
  ///
  /// Shutdown sets this false: new requests answer 503 while in-flight
  /// requests keep streaming to completion.
  void SetAcceptingRequests(bool accepting);

  /// \brief Reports whether new requests are admitted.
  [[nodiscard]] bool IsAcceptingRequests() const;

  /// \brief The number of requests currently being served.
  [[nodiscard]] std::size_t ActiveRequests() const;

  /// \brief Waits until no request is in flight.
  ///
  /// \param timeout The wait budget.
  /// \return        True when every request finished; false on timeout.
  bool WaitUntilIdle(absl::Duration timeout);

  /// \brief Serves one HTTP request, the port of `InfireServiceFuture`.
  ///
  /// Runs as one coroutine on the connection's IO thread: accumulate the
  /// body, parse and tokenise the prompt, admit the task with
  /// backpressure, then stream the tokens as SSE or accumulate them into
  /// the JSON response. Errors map to the reference's status codes.
  ///
  /// \param req  The request, possibly with a chunked body.
  /// \param resp The response to fill or stream through.
  async_simple::coro::Lazy<void> HandleRequest(
      cinatra::coro_http_request& req, cinatra::coro_http_response& resp);

 private:
  // RAII in-flight bookkeeping for the drain wait.
  class InFlightGuard;
  async_simple::coro::Lazy<void> Dispatch(cinatra::coro_http_request& req,
                                          cinatra::coro_http_response& resp);

  // The full streaming state machine of the reference's
  // InfireStreamingBody: token chunks per format, the empty-choice rule,
  // the usage chunk and [DONE].
  async_simple::coro::Lazy<void> StreamResponse(
      ResponseFormat format, base::TokenStream::Receiver& receiver, Usage usage,
      cinatra::coro_http_response& resp, const std::string& request_id);

  // The buffered accumulation of a non-streaming request.
  async_simple::coro::Lazy<void> BufferedResponse(
      base::TokenStream::Receiver& receiver, Usage usage,
      bool expect_tool_calls, cinatra::coro_http_response& resp,
      const std::string& request_id);

  [[nodiscard]] bool IsIdleUnlocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_);

  Options options_;
  std::shared_ptr<scheduler::CommandQueue> admission_;
  std::atomic<bool> accepting_{true};
  mutable absl::Mutex mu_;
  std::size_t active_ ABSL_GUARDED_BY(mu_) = 0;
};

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_INFERENCE_HANDLER_H_
