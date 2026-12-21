#ifndef OPENINFER_CHAT_CHAT_TEMPLATE_H_
#define OPENINFER_CHAT_CHAT_TEMPLATE_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"

namespace minja {
class TemplateNode;
}

namespace openinfer::chat {

/// \brief The chat roles the reference's schema accepts.
///
/// The JSON spellings are the lowercase `system`, `user`, `assistant`,
/// `ipython` and `tool`; anything else is a parse error.
enum class Role {
  kSystem,
  kUser,
  kAssistant,
  kIpython,
  kTool,
};

/// \brief The lowercase JSON name of a role.
///
/// \param role The role.
/// \return Its request/response spelling.
std::string_view RoleName(Role role);

/// \brief The JSON name parsed back; `std::nullopt` for unknown spellings.
std::optional<Role> RoleFromName(std::string_view name);

/// \brief An assistant's prior function call in a Qwen conversation.
struct AssistantToolCall {
  std::string name;
  nlohmann::ordered_json arguments;
};

/// \brief One chat message.
struct Message {
  Role role = Role::kUser;
  std::string content;
  std::vector<AssistantToolCall> tool_calls = {};
};

/// \brief A tool's `parameters` member: the schema type, the optional
/// required-argument list and free-form `properties`.
struct Parameters {
  std::string type;
  std::optional<std::vector<std::string>> required;
  nlohmann::ordered_json properties;
};

/// \brief One tool of a request's `tools` list.
struct Tool {
  std::string name;
  std::string description;
  Parameters parameters;
};

/// \brief The reference's `schema.rs::ChatTemplate`: a chat template
/// rendered with the reference's fixed context (FR-S4), plus the per-model
/// tool-call extraction.
///
/// Infire templates receive `custom_tools` and use minijinja JSON formatting.
/// Qwen templates receive `tools`, optional `enable_thinking` and ordered
/// JSON formatted as in the pinned Transformers templates. Compatibility
/// handling stays in the chat module.
///
/// Immutable after `Create` and safe to share; rendering is `const` and
/// reentrant, so one instance can serve concurrent requests.
class ChatTemplate {
 public:
  /// \brief Parses `source` and returns a ready template.
  ///
  /// \param source The Jinja template text.
  /// \param bos The `bos_token` the context binds.
  /// \param model_type The model whose tool wrapping applies.
  /// \return The template, or `InvalidArgumentError` carrying the parse
  ///         error when the template does not compile.
  static absl::StatusOr<ChatTemplate> Create(const std::string& source,
                                             std::string bos,
                                             config::ModelType model_type);

  /// \brief Renders the prompt for `messages` and `tools`, reading the
  /// local clock for `date_string`.
  ///
  /// \param messages The conversation.
  /// \param tools The request's tools, possibly empty.
  /// \param enable_thinking Optional Qwen flag. Omit to use the template
  /// default. \return The rendered prompt, or the render error (an unregistered
  ///         function, an index out of range, a filter misuse) as
  ///         `UnknownError` with the engine's message.
  absl::StatusOr<std::string> Apply(
      absl::Span<const Message> messages, absl::Span<const Tool> tools,
      std::optional<bool> enable_thinking = std::nullopt) const;

  /// \brief Renders with an injected `date_string`, the deterministic twin
  /// of `Apply` used by tests and fixtures.
  ///
  /// \param messages The conversation.
  /// \param tools The request's tools, possibly empty.
  /// \param date_string Replaces the local date in the context; templates
  ///        that override `date_string` internally ignore it.
  /// \param enable_thinking Optional Qwen flag, as in `Apply`.
  /// \return See `Apply`.
  absl::StatusOr<std::string> ApplyWithDate(
      absl::Span<const Message> messages, absl::Span<const Tool> tools,
      std::string_view date_string,
      std::optional<bool> enable_thinking = std::nullopt) const;

  /// \brief The `bos_token` the context binds.
  const std::string& bos() const { return bos_; }

  /// \brief The model type the tool wrapping follows.
  config::ModelType model_type() const { return model_type_; }

 private:
  ChatTemplate(std::string bos, config::ModelType model_type,
               std::shared_ptr<minja::TemplateNode> root);

  std::string bos_;
  config::ModelType model_type_;
  std::shared_ptr<minja::TemplateNode> root_;
};

}  // namespace openinfer::chat

#endif  // OPENINFER_CHAT_CHAT_TEMPLATE_H_
