#ifndef OPENINFER_SERVING_PD_HANDLER_H_
#define OPENINFER_SERVING_PD_HANDLER_H_

#include "openinfer/chat/prompt.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/serving/coro_http.h"

namespace openinfer::serving {

/// Handles only the bootstrap listener's PUT /prefills/{id}/destination.
async_simple::coro::Lazy<void> AttachDestination(
    cinatra::coro_http_request& request, cinatra::coro_http_response& response,
    std::string_view body, scheduler::CommandQueue& control);

async_simple::coro::Lazy<void> AdmitPrefill(
    const std::string& id, scheduler::InferenceTask task,
    scheduler::CommandQueue& admission, cinatra::coro_http_response& response);

async_simple::coro::Lazy<absl::Status> AdmitDecode(
    const chat::Prompt& prompt, scheduler::InferenceTask task,
    scheduler::CommandQueue& admission, scheduler::CommandQueue& control,
    cinatra::coro_http_connection& connection);

}  // namespace openinfer::serving
#endif  // OPENINFER_SERVING_PD_HANDLER_H_
