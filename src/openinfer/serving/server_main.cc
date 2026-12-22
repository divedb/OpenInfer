#include "openinfer/serving/server_main.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/engine/testing/fake_executor.h"

namespace openinfer::serving {
namespace {

absl::StatusOr<std::string> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return absl::NotFoundError(absl::StrCat("cannot open ", path));
  }
  std::ostringstream bytes;
  bytes << file.rdbuf();
  if (file.bad()) {
    return absl::DataLossError(absl::StrCat("cannot read ", path));
  }
  return std::move(bytes).str();
}

absl::StatusOr<std::unique_ptr<engine::ModelExecutor>> FakeFactory(
    const model::ModelBundle& bundle, const config::RuntimeOptions& options) {
  const auto& scheduler = options.scheduler;
  const auto tp = options.parallel.tensor_parallel_size;
  const auto pp = options.parallel.pipeline_parallel_size;
  const auto slots = std::min<std::size_t>(
      1024, std::min<std::size_t>(1024, scheduler.task_limit) * tp);
  const auto limit = bundle.config().max_position_embeddings;
  if (scheduler.max_batch_tokens < engine::kTokensPerPage ||
      scheduler.max_batch_tokens > std::numeric_limits<std::uint32_t>::max()) {
    return absl::InvalidArgumentError(
        "max-batch-tokens must fit a page and a uint32");
  }
  engine::testing::FakeExecutorOptions fake;
  fake.pipeline_depth = pp;
  fake.max_slots = std::min(slots, scheduler.max_batch_tokens);
  fake.page_cnt =
      std::max<std::size_t>(1024, (limit - 1) / engine::kTokensPerPage + 1);
  if (options.disagg.IsDisaggregated()) {
    fake.cache = std::make_shared<engine::testing::FakeCache>();
    fake.page_cnt = (limit - 1) / engine::kTokensPerPage + 1 + 32;
  }
  fake.first_token = 0;
  fake.eos_token = 99;
  fake.tokens_per_slot = 6;
  fake.max_batch_tokens = scheduler.max_batch_tokens;
  fake.max_task_tokens = limit;
  return std::make_unique<engine::testing::FakeExecutor>(fake);
}

}  // namespace

Server::Server(ServerArgs args, model::ModelBundle bundle)
    : args_(std::move(args)), bundle_(std::move(bundle)) {}

absl::StatusOr<std::unique_ptr<Server>> Server::Start(ServerArgs args,
                                                      ExecutorFactory factory) {
  try {
    const auto start = absl::Now();
    OPENINFER_ASSIGN_OR_RETURN(
        auto bundle, model::ModelBundle::Open(args.runtime.server.model_path));
    OPENINFER_RETURN_IF_ERROR(args.runtime.ValidateForModel(bundle.config()));
    std::cout << "Model parsed in " << absl::FormatDuration(absl::Now() - start)
              << '\n';
    auto server =
        std::unique_ptr<Server>(new Server(std::move(args), std::move(bundle)));
    OPENINFER_RETURN_IF_ERROR(server->Initialize(std::move(factory)));
    return server;
  } catch (const std::exception& e) {
    return absl::InternalError(absl::StrCat("server startup: ", e.what()));
  }
}

absl::Status Server::Initialize(ExecutorFactory factory) {
  auto& runtime = args_.runtime;
  const auto& settings = runtime.server;
  auto& config = bundle_.config_mut();
  const auto start = absl::Now();
  if (runtime.disagg.IsDisaggregated() && !args_.fake_executor) {
    return absl::UnimplementedError("host PD requires --fake-executor");
  }
  if (!factory) {
    if (!args_.fake_executor) {
      return absl::UnimplementedError("host build requires --fake-executor");
    }
    factory = FakeFactory;
  }
  if (settings.max_model_len) {
    config.max_position_embeddings =
        std::min(config.max_position_embeddings, *settings.max_model_len);
  }
  const auto length = config.max_position_embeddings;
  if (length == 0 || length > std::numeric_limits<std::uint32_t>::max()) {
    return absl::InvalidArgumentError("invalid model context length");
  }
  OPENINFER_ASSIGN_OR_RETURN(auto bytes, ReadFile(bundle_.tokenizer_path()));
  OPENINFER_ASSIGN_OR_RETURN(auto raw,
                             tokenizer::HfTokenizer::FromBytes(bytes));
  OPENINFER_ASSIGN_OR_RETURN(auto decode,
                             tokenizer::HfTokenizer::FromBytes(bytes));
  OPENINFER_RETURN_IF_ERROR(raw.SetEncodeSpecialTokens(false));
  OPENINFER_RETURN_IF_ERROR(decode.SetEncodeSpecialTokens(true));
  std::string bos;
  if (config.bos_token_id) {
    const auto token =
        raw.IdToToken(static_cast<std::uint32_t>(*config.bos_token_id));
    if (!token && !args_.fake_executor) {
      return absl::InvalidArgumentError("missing BOS token");
    }
    bos = token.value_or("");
  }
  std::string source;
  if (settings.chat_template_path) {
    OPENINFER_ASSIGN_OR_RETURN(source, ReadFile(*settings.chat_template_path));
  } else if (const auto& bundled = bundle_.chat_template();
             bundled.has_value()) {
    source = *bundled;
  } else if (args_.fake_executor) {
    source = "{{ messages[0].content }}";
  } else {
    return absl::InvalidArgumentError(
        "no chat template in bundle or --chat-template");
  }
  OPENINFER_ASSIGN_OR_RETURN(
      auto chat_template,
      chat::ChatTemplate::Create(source, std::move(bos), config.model_type));
  InferenceHandler::Options handler{
      .tokenizer = std::make_shared<tokenizer::HfTokenizer>(std::move(decode)),
      .raw_tokenizer = std::make_shared<tokenizer::HfTokenizer>(std::move(raw)),
      .chat_template =
          std::make_shared<chat::ChatTemplate>(std::move(chat_template)),
      .max_context_window =
          std::min(length, settings.max_context_window.value_or(length))};
  OPENINFER_RETURN_IF_ERROR(model_.Start(bundle_, runtime, std::move(factory)));
  std::cout << "Model loaded in " << absl::FormatDuration(absl::Now() - start)
            << '\n';
  handler.role = runtime.disagg.role;
  handler.control = model_.control();
  if (runtime.disagg.role == config::ExecutionRole::kPrefill) {
    auto bootstrap_options = handler;
    bootstrap_options.bootstrap = true;
    bootstrap_handler_ = std::make_unique<InferenceHandler>(
        std::move(bootstrap_options), model_.admission());
    bootstrap_ = std::make_unique<HttpInferenceServer>(
        HttpInferenceServer::Options{runtime.disagg.bootstrap_ip,
                                     runtime.disagg.prefill_port, 2},
        bootstrap_handler_.get());
    OPENINFER_RETURN_IF_ERROR(bootstrap_->Start());
  }
  handler_ = std::make_unique<InferenceHandler>(std::move(handler),
                                                model_.admission());
  http_ = std::make_unique<HttpInferenceServer>(
      HttpInferenceServer::Options{settings.listen_ip, settings.listen_port},
      handler_.get());
  OPENINFER_RETURN_IF_ERROR(http_->Start());
  std::cout << "Ready to handle requests\nListening on " << settings.listen_ip
            << ":" << port() << '\n'
            << std::flush;
  return absl::OkStatus();
}

Server::~Server() { (void)Shutdown(); }

absl::Status Server::Shutdown(absl::Duration timeout) {
  if (!http_) {
    return model_.Stop();
  }
  handler_->SetAcceptingRequests(false);
  http_->StopAccepting();
  const auto deadline = absl::Now() + timeout;
  bool drained = handler_->WaitUntilIdle(timeout);
  if (bootstrap_) {
    bootstrap_->StopAccepting();
    bootstrap_handler_->SetAcceptingRequests(false);
    drained =
        bootstrap_handler_->WaitUntilIdle(deadline - absl::Now()) && drained;
    if (!drained) {
      bootstrap_->CloseConnections();
    }
  }
  if (!drained) {
    http_->CloseConnections();
  }
  auto status = model_.Stop();
  if (bootstrap_) {
    bootstrap_->Stop();
  }
  http_->Stop();
  http_.reset();
  if (!status.ok()) {
    return status;
  }
  if (!drained) {
    return absl::DeadlineExceededError("request drain timed out");
  }
  return status;
}

}  // namespace openinfer::serving
