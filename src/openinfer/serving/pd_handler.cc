#include "openinfer/serving/pd_handler.h"

#include <asio/bind_cancellation_slot.hpp>
#include <chrono>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/strings/str_cat.h"
#include "ylt/coro_http/coro_http_client.hpp"

namespace openinfer::serving {
namespace {
using Clock = std::chrono::steady_clock;
using async_simple::coro::Lazy;
constexpr auto kTimeout = std::chrono::seconds(300);

template <class T>
Lazy<absl::StatusOr<T>> AwaitReply(scheduler::ReplyReceiver<T>& reply,
                                   cinatra::coro_http_connection& conn) {
  const auto deadline = Clock::now() + kTimeout;
  while (true) {
    // Either consume an existing reservation or make Send fail so the
    // scheduler releases it. A separate last poll and close would race.
    const bool disconnected = !conn.tcp_socket().is_open();
    const bool expired = Clock::now() >= deadline;
    auto result = reply.TryRecv(disconnected || expired);
    if (result.kind != scheduler::ReplyReceiver<T>::Try::kEmpty) {
      co_return std::move(result.value);
    }
    if (disconnected) {
      co_return absl::CancelledError("client disconnected");
    }
    if (expired) {
      co_return absl::DeadlineExceededError("PD request timed out");
    }
    coro_io::period_timer timer(conn.tcp_socket().get_executor(),
                                std::chrono::milliseconds(1));
    co_await timer.async_await();
  }
}

void Receipt(cinatra::coro_http_response& resp,
             absl::StatusOr<disagg::TransferReceipt> result) {
  auto body = result.ok() ? disagg::ToJson(*result)
                          : absl::StatusOr<std::string>(result.status());
  resp.set_status(body.ok() ? cinatra::status_type::ok
                            : cinatra::status_type::bad_request);
  resp.add_header("content-type",
                  body.ok() ? "application/json" : "text/plain");
  resp.set_content(body.ok() ? std::move(*body)
                             : absl::StrCat(body.status().message(), "\n"));
}

bool ValidId(std::string_view id) {
  return !id.empty() && id.size() <= 256 &&
         id.find_first_not_of(
             "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
             "_") == std::string_view::npos;
}

Lazy<absl::Status> PutAndStart(const chat::Prompt& prompt,
                               disagg::Destination destination,
                               scheduler::CommandQueue& control,
                               cinatra::coro_http_connection& conn) {
  const auto id = prompt.request_id.value_or("");
  if (!conn.tcp_socket().is_open()) {
    co_return absl::CancelledError("decode client disconnected");
  }
  auto body = disagg::ToJson(
      disagg::AttachDestinationRequest{1, std::move(destination)});
  if (!body.ok()) {
    co_return body.status();
  }
  // The fake data plane is local to one host. Never follow a client-supplied
  // address outside the loopback interface.
  std::error_code ec;
  const auto port = prompt.prefill_port.value_or(0);
  const auto address =
      asio::ip::make_address(prompt.prefill_host.value_or(""), ec);
  if (ec || !address.is_v4() || !address.is_loopback() || port == 0) {
    co_return absl::InvalidArgumentError(
        "host PD requires a loopback prefill endpoint");
  }
  const auto url = absl::StrCat("http://", address.to_string(), ":", port,
                                "/prefills/", id, "/destination");
  auto client = std::make_shared<coro_http::coro_http_client>(
      static_cast<asio::io_context&>(conn.tcp_socket().get_executor().context())
          .get_executor());
  client->set_conn_timeout(kTimeout);
  client->set_req_timeout(kTimeout);
  // The fake transport writes exclusively to a private staging inode.
  // On disconnect we may abort the PUT without exposing live cache pages.
  asio::cancellation_signal cancel;
  conn.tcp_socket().async_wait(
      asio::ip::tcp::socket::wait_read,
      asio::bind_cancellation_slot(
          cancel.slot(), [weak = std::weak_ptr(client)](std::error_code) {
            if (auto live = weak.lock()) {
              live->close();
            }
          }));
  const absl::Cleanup stop_watching = [&cancel] {
    cancel.emit(asio::cancellation_type::terminal);
  };
  const auto result =
      co_await client->async_put(url, std::move(*body), cinatra::JSON);
  if (result.net_err || result.status != 200) {
    co_return absl::UnavailableError(absl::StrCat(
        "prefill destination failed: ", result.status, " ", result.resp_body));
  }
  auto receipt = disagg::ParseTransferReceipt(result.resp_body);
  if (!receipt.ok()) {
    co_return receipt.status();
  }
  if (!conn.tcp_socket().is_open()) {
    co_return absl::CancelledError("decode client disconnected");
  }
  auto [reply, receiver] = scheduler::MakeReply<scheduler::UnitReply>();
  scheduler::StartDecodeCommand command{id, std::move(*receipt),
                                        std::move(reply)};
  auto sent = co_await control.Send(std::move(command));
  if (!sent.ok()) {
    co_return sent;
  }
  auto started = co_await AwaitReply(receiver, conn);
  co_return started.status();
}
}  // namespace

Lazy<void> AttachDestination(cinatra::coro_http_request& req,
                             cinatra::coro_http_response& resp,
                             std::string_view body,
                             scheduler::CommandQueue& control) {
  auto path = req.get_url();
  constexpr std::string_view prefix = "/prefills/";
  constexpr std::string_view suffix = "/destination";
  if (req.get_method() != "PUT" || !path.starts_with(prefix) ||
      !path.ends_with(suffix) || path.size() <= prefix.size() + suffix.size()) {
    resp.set_status(cinatra::status_type::not_found);
    resp.set_content("not found");
    co_return;
  }
  const auto id =
      path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
  auto destination = disagg::ParseAttachDestinationRequest(body);
  if (!ValidId(id) || !destination.ok()) {
    Receipt(resp, absl::InvalidArgumentError("invalid destination"));
    co_return;
  }
  auto [reply, receiver] = scheduler::MakeReply<disagg::TransferReceipt>();
  scheduler::AttachPrefillDestinationCommand command{
      std::string(id), std::move(*destination), std::move(reply)};
  auto status = co_await control.Send(std::move(command));
  if (!status.ok()) {
    Receipt(resp, status);
  } else {
    Receipt(resp, co_await AwaitReply(receiver, *req.get_conn()));
  }
}

Lazy<void> AdmitPrefill(const std::string& id, scheduler::InferenceTask task,
                        scheduler::CommandQueue& admission,
                        cinatra::coro_http_response& resp) {
  if (!ValidId(id)) {
    Receipt(resp, absl::InvalidArgumentError(
                      "prefill request requires non-empty request_id"));
    co_return;
  }
  auto [reply, receiver] = scheduler::MakeReply<disagg::TransferReceipt>();
  scheduler::AdmitPrefillCommand command{id, std::move(task), std::move(reply)};
  auto status = co_await admission.Send(std::move(command));
  if (!status.ok()) {
    Receipt(resp, status);
  } else {
    Receipt(resp, co_await AwaitReply(receiver, *resp.get_conn()));
  }
}

Lazy<absl::Status> AdmitDecode(const chat::Prompt& prompt,
                               scheduler::InferenceTask task,
                               scheduler::CommandQueue& admission,
                               scheduler::CommandQueue& control,
                               cinatra::coro_http_connection& conn) {
  const auto id = prompt.request_id.value_or("");
  if (!ValidId(id)) {
    co_return absl::InvalidArgumentError("invalid request_id");
  }
  auto [reply, receiver] = scheduler::MakeReply<disagg::Destination>();
  scheduler::PrepareDecodeCommand command{id, std::move(task),
                                          std::move(reply)};
  auto sent = co_await admission.Send(std::move(command));
  if (!sent.ok()) {
    co_return sent;
  }
  auto destination = co_await AwaitReply(receiver, conn);
  if (!destination.ok()) {
    co_return destination.status();
  }
  auto result =
      co_await PutAndStart(prompt, std::move(*destination), control, conn);
  // Host transfers target a unique staging inode. Cancellation unlinks it
  // before slot reuse, including on ambiguous PUT failures.
  if (!result.ok()) {
    scheduler::CancelDecodeCommand cancel{id};
    auto cancelled = co_await control.Send(std::move(cancel));
    if (!cancelled.ok()) {
      co_return cancelled;
    }
  }
  co_return result;
}

}  // namespace openinfer::serving
