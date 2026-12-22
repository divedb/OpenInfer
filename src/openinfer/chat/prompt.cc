#include "openinfer/chat/prompt.h"

#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"

namespace openinfer::chat {
namespace {

using Json = nlohmann::ordered_json;

// The JSON parser normally overwrites duplicate keys. Check them as it
// builds the object, tracking an independent set for each nested object.
absl::StatusOr<Json> ParseBody(std::string_view body) {
  if (body.starts_with("\xEF\xBB\xBF")) {
    return absl::InvalidArgumentError("expected value at line 1 column 1");
  }
  std::vector<std::set<std::string>> scopes;
  std::optional<std::string> duplicate;
  const auto check_keys = [&](int /*depth*/, Json::parse_event_t event,
                              Json& value) {
    if (event == Json::parse_event_t::object_start) {
      scopes.emplace_back();
    } else if (event == Json::parse_event_t::object_end) {
      scopes.pop_back();
    } else if (event == Json::parse_event_t::key && !duplicate.has_value()) {
      const auto& key = value.get_ref<const std::string&>();
      if (!scopes.back().insert(key).second) {
        duplicate = key;
      }
    }
    return true;
  };
  auto object = Json::parse(body, check_keys, /*allow_exceptions=*/false);
  if (duplicate.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("duplicate field `", *duplicate, "`"));
  }
  if (!object.is_object()) {
    return absl::InvalidArgumentError("expected a JSON request object");
  }
  return object;
}

/// \brief A required string member.
std::optional<std::string> JsonString(const Json& value) {
  if (value.is_string()) {
    return value.get<std::string>();
  }
  return std::nullopt;
}

template <typename UInt>
std::optional<UInt> JsonUnsigned(const Json& value) {
  if (!value.is_number_unsigned()) {
    return std::nullopt;
  }
  const auto raw = value.get<std::uint64_t>();
  if (raw > std::numeric_limits<UInt>::max()) {
    return std::nullopt;
  }
  return static_cast<UInt>(raw);
}

/// \brief An `f32`: any JSON number, rounded like serde's `as f32` cast.
std::optional<float> JsonF32(const Json& value) {
  if (value.is_number()) {
    return static_cast<float>(value.get<double>());
  }
  return std::nullopt;
}

/// \brief The `parameters` member of a tool.
std::optional<Parameters> ParseParameters(const Json& value) {
  if (!value.is_object()) {
    return std::nullopt;
  }
  Parameters parameters;

  const auto type = value.find("type");
  if (type == value.end()) {
    return std::nullopt;
  }
  auto type_name = JsonString(*type);
  if (!type_name.has_value()) {
    return std::nullopt;
  }
  parameters.type = std::move(*type_name);

  const auto required = value.find("required");
  if (required != value.end() && !required->is_null()) {
    if (!required->is_array()) {
      return std::nullopt;
    }
    std::vector<std::string> names;
    names.reserve(required->size());
    for (const Json& name : *required) {
      auto text = JsonString(name);
      if (!text.has_value()) {
        return std::nullopt;
      }
      names.push_back(std::move(*text));
    }
    parameters.required = std::move(names);
  }

  const auto properties = value.find("properties");
  if (properties == value.end()) {
    return std::nullopt;
  }
  // Free-form JSON, null included.
  parameters.properties = *properties;
  return parameters;
}

/// \brief One `tools` element: `name`, `description` and `parameters` are
/// all required; unknown members are ignored.
std::optional<Tool> ParseTool(const Json& value) {
  if (!value.is_object()) {
    return std::nullopt;
  }
  Tool tool;

  const auto name = value.find("name");
  auto name_text = name == value.end() ? std::nullopt : JsonString(*name);
  if (!name_text.has_value()) {
    return std::nullopt;
  }
  tool.name = std::move(*name_text);

  const auto description = value.find("description");
  auto description_text =
      description == value.end() ? std::nullopt : JsonString(*description);
  if (!description_text.has_value()) {
    return std::nullopt;
  }
  tool.description = std::move(*description_text);

  const auto parameters = value.find("parameters");
  if (parameters == value.end()) {
    return std::nullopt;
  }
  auto parsed = ParseParameters(*parameters);
  if (!parsed.has_value()) {
    return std::nullopt;
  }
  tool.parameters = std::move(*parsed);
  return tool;
}

/// \brief A `tools` member: absent means empty, `null` is a type error.
std::optional<std::vector<Tool>> ParseTools(const Json& object, bool qwen) {
  const auto tools = object.find("tools");
  if (tools == object.end()) {
    return std::vector<Tool>();
  }
  if (!tools->is_array()) {
    return std::nullopt;
  }
  std::vector<Tool> parsed;
  parsed.reserve(tools->size());
  for (const Json& tool : *tools) {
    const bool wrapped = qwen && tool.contains("type") &&
                         tool.at("type") == "function" &&
                         tool.contains("function");
    auto entry = ParseTool(wrapped ? tool.at("function") : tool);
    if (!entry.has_value()) {
      return std::nullopt;
    }
    if (!qwen) {
      // The reference stores free-form JSON in a sorted map. Qwen
      // preserves the order in which the request declares properties.
      entry->parameters.properties =
          nlohmann::json(entry->parameters.properties);
    }
    parsed.push_back(std::move(*entry));
  }
  return parsed;
}

/// \brief One `messages` element: a known lowercase role and a string
/// content, nothing else.
std::optional<Message> ParseMessage(const Json& value, bool qwen) {
  if (!value.is_object()) {
    return std::nullopt;
  }
  const auto role = value.find("role");
  if (role == value.end() || !role->is_string()) {
    return std::nullopt;
  }
  auto role_enum = RoleFromName(role->get<std::string>());
  if (!role_enum.has_value()) {
    return std::nullopt;
  }

  const auto content = value.find("content");
  if (content == value.end() || !content->is_string()) {
    return std::nullopt;
  }
  Message message{*role_enum, content->get<std::string>()};
  if (!qwen || !value.contains("tool_calls")) {
    return message;
  }
  const Json& calls = value.at("tool_calls");
  if (message.role != Role::kAssistant || !calls.is_array()) {
    return std::nullopt;
  }
  for (const auto& call : calls) {
    if (!call.contains("function")) {
      return std::nullopt;
    }
    const Json& fn = call.at("function");
    if (!fn.contains("name") || !fn.at("name").is_string() ||
        !fn.contains("arguments") || !fn.at("arguments").is_object()) {
      return std::nullopt;
    }
    message.tool_calls.push_back(
        {fn.at("name").get<std::string>(), fn.at("arguments")});
  }
  return message;
}

/// \brief The untagged prompt variant: a string `prompt` member; the
/// other members must type-check when present.
std::optional<TextPrompt> ParseTextPrompt(const Json& object, bool qwen) {
  const auto prompt = object.find("prompt");
  if (prompt == object.end() || !prompt->is_string()) {
    return std::nullopt;
  }

  TextPrompt parsed;
  parsed.prompt = prompt->get<std::string>();

  const auto raw = object.find("raw");
  if (raw != object.end()) {
    if (!raw->is_boolean()) {
      return std::nullopt;
    }
    parsed.raw = raw->get<bool>();
  }

  auto tools = ParseTools(object, qwen);
  if (!tools.has_value()) {
    return std::nullopt;
  }
  parsed.tools = std::move(*tools);
  return parsed;
}

/// \brief The untagged chat variant: a `messages` array.
std::optional<ChatPrompt> ParseChatPrompt(const Json& object, bool qwen) {
  const auto messages = object.find("messages");
  if (messages == object.end() || !messages->is_array()) {
    return std::nullopt;
  }

  ChatPrompt parsed;
  parsed.messages.reserve(messages->size());
  for (const Json& message : *messages) {
    auto entry = ParseMessage(message, qwen);
    if (!entry.has_value()) {
      return std::nullopt;
    }
    parsed.messages.push_back(std::move(*entry));
  }

  auto tools = ParseTools(object, qwen);
  if (!tools.has_value()) {
    return std::nullopt;
  }
  parsed.tools = std::move(*tools);
  return parsed;
}

std::optional<bool> JsonBool(const Json& value) {
  if (!value.is_boolean()) {
    return std::nullopt;
  }
  return value.get<bool>();
}

// An omitted field keeps its default. Only optional controls accept null.
template <typename T, typename Parse>
absl::Status ReadControl(const Json& object, const char* name, T& target,
                         Parse parse) {
  const auto it = object.find(name);
  if (it == object.end()) {
    return absl::OkStatus();
  }
  constexpr bool kOptional = std::is_same_v<T, decltype(parse(*it))>;
  if constexpr (kOptional) {
    if (it->is_null()) {
      target = std::nullopt;
      return absl::OkStatus();
    }
  }
  const auto value = parse(*it);
  if (!value.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("field ", name, " has the wrong type"));
  }
  if constexpr (kOptional) {
    target = value;
  } else {
    target = *value;
  }
  return absl::OkStatus();
}

absl::Status ParseFloatControls(const Json& object, Prompt& out) {
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "temperature", out.temperature, JsonF32));
  OPENINFER_RETURN_IF_ERROR(ReadControl(object, "top_p", out.top_p, JsonF32));
  OPENINFER_RETURN_IF_ERROR(ReadControl(object, "repetition_penalty",
                                        out.repetition_penalty, JsonF32));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "frequency_penalty", out.frequency_penalty, JsonF32));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "presence_penalty", out.presence_penalty, JsonF32));
  return absl::OkStatus();
}

absl::Status ParseControls(const Json& object, Prompt& out) {
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "request_id", out.request_id, JsonString));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "prefill_host", out.prefill_host, JsonString));
  OPENINFER_RETURN_IF_ERROR(ReadControl(
      object, "prefill_port", out.prefill_port, JsonUnsigned<std::uint16_t>));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "stream", out.stream, JsonBool));
  OPENINFER_RETURN_IF_ERROR(ReadControl(object, "max_tokens", out.max_tokens,
                                        JsonUnsigned<std::size_t>));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "ignore_eos", out.ignore_eos, JsonBool));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "top_k", out.top_k, JsonUnsigned<std::uint32_t>));
  OPENINFER_RETURN_IF_ERROR(
      ReadControl(object, "seed", out.seed, JsonUnsigned<std::uint64_t>));
  return ParseFloatControls(object, out);
}

}  // namespace

PromptTokenizeError PromptTokenizeError::EmptyPrompt() {
  return {PromptTokenizeErrorKind::kEmptyPrompt, 0, std::string()};
}

PromptTokenizeError PromptTokenizeError::MaxTokensZero() {
  return {PromptTokenizeErrorKind::kMaxTokensZero, 0, std::string()};
}

PromptTokenizeError PromptTokenizeError::ExceededContextWindow(
    std::size_t prompt_len) {
  return {PromptTokenizeErrorKind::kExceededContextWindow, prompt_len,
          std::string()};
}

PromptTokenizeError PromptTokenizeError::Processing(std::string message) {
  return {PromptTokenizeErrorKind::kProcessing, 0, std::move(message)};
}

PromptTokenizeError::PromptTokenizeError(PromptTokenizeErrorKind kind,
                                         std::size_t prompt_len,
                                         std::string message)
    : kind_(kind), prompt_len_(prompt_len), message_(std::move(message)) {}

std::optional<std::string_view> PromptTokenizeError::ClientMessage() const {
  switch (kind_) {
    case PromptTokenizeErrorKind::kEmptyPrompt:
      return std::string_view(
          "prompt must contain at least one effective token");
    case PromptTokenizeErrorKind::kMaxTokensZero:
      return std::string_view("max_tokens must be greater than zero");
    case PromptTokenizeErrorKind::kExceededContextWindow:
    case PromptTokenizeErrorKind::kProcessing:
      return std::nullopt;
  }
  return std::nullopt;
}

std::string PromptTokenizeError::DebugString() const {
  switch (kind_) {
    case PromptTokenizeErrorKind::kEmptyPrompt:
      return "EmptyPrompt";
    case PromptTokenizeErrorKind::kMaxTokensZero:
      return "MaxTokensZero";
    case PromptTokenizeErrorKind::kExceededContextWindow:
      return absl::StrCat("ExceededContextWindow(", prompt_len_, ")");
    case PromptTokenizeErrorKind::kProcessing:
      return absl::StrCat("Processing(\"", message_, "\")");
  }
  return {};
}

absl::Status Prompt::ValidateDisaggregation() const {
  if (prefill_host.has_value() != prefill_port.has_value()) {
    return absl::InvalidArgumentError(
        "prefill_host and prefill_port must be provided together");
  }
  if (prefill_host && (!request_id || request_id->empty())) {
    return absl::InvalidArgumentError(
        "prefill fields require non-empty request_id");
  }
  if (prefill_host && prefill_host->empty()) {
    return absl::InvalidArgumentError("prefill_host must not be empty");
  }
  return absl::OkStatus();
}

absl::StatusOr<Prompt> Prompt::Parse(
    std::string_view body, std::optional<config::ModelType> model_type) {
  OPENINFER_ASSIGN_OR_RETURN(const Json object, ParseBody(body));
  const bool qwen = model_type.has_value() && config::IsQwen(*model_type);
  Prompt out;
  if (qwen && object.contains("enable_thinking")) {
    if (!object.at("enable_thinking").is_boolean()) {
      return absl::InvalidArgumentError("enable_thinking must be a boolean");
    }
    out.enable_thinking = object.at("enable_thinking").get<bool>();
  }
  if (auto text = ParseTextPrompt(object, qwen); text.has_value()) {
    out.kind = std::move(*text);
  } else if (auto chat = ParseChatPrompt(object, qwen); chat.has_value()) {
    out.kind = std::move(*chat);
  } else {
    // The error text of serde's untagged enum, for log greppability.
    return absl::InvalidArgumentError(
        "data did not match any variant of untagged enum PromptKind");
  }

  OPENINFER_RETURN_IF_ERROR(ParseControls(object, out));
  return out;
}

TokenizeResult Prompt::Tokenize(
    const ChatTemplate& chat_template, const tokenizer::HfTokenizer& tokenizer,
    std::optional<std::size_t> max_context_window) const {
  if (max_tokens == 0) {
    return PromptTokenizeError::MaxTokensZero();
  }
  const auto* text = std::get_if<TextPrompt>(&kind);
  if (text != nullptr && text->raw && text->prompt.empty()) {
    // Reject the explicit raw-empty edge before invoking a tokenizer;
    // unlike templated prompts, raw mode has no BOS/template fallback.
    return PromptTokenizeError::EmptyPrompt();
  }

  // The text to encode per FR-S3.
  absl::StatusOr<std::string> to_encode;
  if (text != nullptr && text->raw) {
    to_encode = text->prompt;
  } else if (text != nullptr) {
    if (!text->tools.empty()) {
      // Non-raw with tools: a single user message through the template.
      to_encode = chat_template.Apply(
          std::vector<Message>{Message{Role::kUser, text->prompt}}, text->tools,
          enable_thinking);
    } else {
      to_encode = absl::StrCat(chat_template.bos(), text->prompt);
    }
  } else {
    const auto& chat = std::get<ChatPrompt>(kind);
    to_encode = chat_template.Apply(chat.messages, chat.tools, enable_thinking);
  }
  if (!to_encode.ok()) {
    return PromptTokenizeError::Processing(
        std::string(to_encode.status().message()));
  }

  auto encoded = tokenizer.Encode(*to_encode);
  if (!encoded.ok()) {
    return PromptTokenizeError::Processing(
        std::string(encoded.status().message()));
  }
  if (encoded->empty()) {
    // Tokenizer/template changes can create an empty effective prompt
    // even when the request text itself was non-empty. Never enqueue a
    // zero-row prefill task.
    return PromptTokenizeError::EmptyPrompt();
  }
  if (max_context_window.has_value() &&
      encoded->size() >= *max_context_window) {
    return PromptTokenizeError::ExceededContextWindow(encoded->size());
  }
  return std::move(*encoded);
}

}  // namespace openinfer::chat
