#ifndef OPENINFER_CHAT_PROMPT_H_
#define OPENINFER_CHAT_PROMPT_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/chat_template.h"
#include "openinfer/tokenizer/hf_tokenizer.h"

namespace openinfer::chat {

/// \brief The `prompt` variant of `PromptKind`: a text prompt with its
/// `raw` flag and its tools.
struct TextPrompt {
  std::string prompt;
  bool raw = false;
  std::vector<Tool> tools;
};

/// \brief The `messages` variant of `PromptKind`.
struct ChatPrompt {
  std::vector<Message> messages;
  std::vector<Tool> tools;
};

/// \brief The request body's prompt kind, the untagged enum of the
/// reference: a body with a string `prompt` is the text variant (a
/// `messages` member is then ignored), otherwise the chat variant is
/// tried.
using PromptKind = std::variant<TextPrompt, ChatPrompt>;

/// \brief The kinds of `PromptTokenizeError`.
enum class PromptTokenizeErrorKind {
  kEmptyPrompt,
  kMaxTokensZero,
  kExceededContextWindow,
  kProcessing,
};

/// \brief The reference's `PromptTokenizeError` as a value type.
///
/// `kProcessing` carries the engine or tokenizer message; the client
/// message is the text the service sends with status 400, `std::nullopt`
/// when it answers 500 instead.
class PromptTokenizeError {
 public:
  static PromptTokenizeError EmptyPrompt();
  static PromptTokenizeError MaxTokensZero();
  static PromptTokenizeError ExceededContextWindow(std::size_t prompt_len);
  static PromptTokenizeError Processing(std::string message);

  PromptTokenizeErrorKind kind() const { return kind_; }

  /// \brief The offending prompt length, for `kExceededContextWindow`.
  std::size_t prompt_len() const { return prompt_len_; }

  /// \brief The failure message, for `kProcessing`.
  const std::string& message() const { return message_; }

  /// \brief The 400 client text; `std::nullopt` for a 500.
  std::optional<std::string_view> ClientMessage() const;

  /// \brief The `{:?}` spelling the reference logs.
  std::string DebugString() const;

 private:
  PromptTokenizeError(PromptTokenizeErrorKind kind, std::size_t prompt_len,
                      std::string message);

  PromptTokenizeErrorKind kind_;
  std::size_t prompt_len_ = 0;
  std::string message_;
};

/// \brief The outcome of `Prompt::Tokenize`: the prompt ids or the error.
using TokenizeResult =
    std::variant<std::vector<std::uint32_t>, PromptTokenizeError>;

/// \brief A request: the prompt kind and the sampling controls, the
/// reference's `schema.rs::Prompt` (FR-S3).
///
/// `Parse` follows serde's untagged rules: unknown fields are ignored,
/// explicit `null` is `None` for the optional fields and a type error for
/// the others, and duplicate keys are rejected.
struct Prompt {
  PromptKind kind = TextPrompt{};
  std::optional<bool> enable_thinking;
  bool stream = false;
  std::size_t max_tokens = 256;
  bool ignore_eos = false;
  float temperature = 0.6F;
  std::optional<float> top_p;
  std::optional<std::uint32_t> top_k;
  std::optional<std::uint64_t> seed;
  std::optional<float> repetition_penalty;
  std::optional<float> frequency_penalty;
  std::optional<float> presence_penalty;

  std::optional<std::string> request_id;
  std::optional<std::string> prefill_host;
  std::optional<std::uint16_t> prefill_port;

  /// \brief Checks the prefill endpoint and request ID before tokenization.
  [[nodiscard]] absl::Status ValidateDisaggregation() const;

  /// \brief Parses a request body.
  ///
  /// \param body The exact request text.
  /// \param model_type Selects Qwen tool envelopes and thinking controls.
  /// \return The prompt or `InvalidArgument` for a malformed request.
  static absl::StatusOr<Prompt> Parse(
      std::string_view body,
      std::optional<config::ModelType> model_type = std::nullopt);

  /// \brief Produces the prompt ids exactly as the reference's
  /// `Prompt::tokenize` (FR-S3).
  ///
  /// The order of the rejections: `max_tokens == 0` first, then the
  /// explicit raw-empty prompt, then tokenisation, then an empty result,
  /// then the context window (`prompt_len >= max_context_window`).
  ///
  /// \param chat_template The request's chat template.
  /// \param tokenizer The raw prompt tokenizer (special tokens not
  ///                  extracted).
  /// \param max_context_window The model's context window, if enforced.
  /// \return The prompt ids, or the `PromptTokenizeError`.
  TokenizeResult Tokenize(const ChatTemplate& chat_template,
                          const tokenizer::HfTokenizer& tokenizer,
                          std::optional<std::size_t> max_context_window) const;
};

}  // namespace openinfer::chat

#endif  // OPENINFER_CHAT_PROMPT_H_
