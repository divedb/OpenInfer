#include "openinfer/chat/chat_template.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/time/civil_time.h"
#include "absl/time/clock.h"
#include "minja/minja.hpp"
#include "openinfer/chat/template_syntax.h"

namespace openinfer::chat {
namespace {

using minja::ArgumentsValue;
using minja::Context;
using minja::Value;

// minja's Value converts from ordered_json (its own alias); the structured
// context entries are built in the reference's struct field order.
using OrderedJson = nlohmann::ordered_json;

constexpr std::array<std::string_view, 12> kMonthNames = {
    "January", "February", "March",     "April",   "May",      "June",
    "July",    "August",   "September", "October", "November", "December"};

/// The date format of `schema.rs::local_time`, `%-d %B %C%y`: the day
/// without padding, the English month name, the zero-padded century and
/// the zero-padded year within it. English regardless of locale, like
/// chrono's `%B`.
std::string LocalDateString() {
  const absl::CivilDay today =
      absl::ToCivilDay(absl::Now(), absl::LocalTimeZone());
  const int year = static_cast<int>(today.year());
  const int century = year / 100;
  const int year_of_century = year % 100;
  const auto zero_pad2 = [](int value) {
    return value < 10 ? absl::StrCat("0", value) : absl::StrCat(value);
  };
  return absl::StrCat(
      today.day(), " ",
      kMonthNames.at(static_cast<std::size_t>(today.month() - 1)), " ",
      zero_pad2(century), zero_pad2(year_of_century));
}

/// The `tojson` filter of the render context, overriding minja's global:
/// sorted keys and HTML-sensitive escapes, exactly the serialisation the
/// reference renders pin.
Value ToJsonFilter() {
  return Value::callable(
      [](const std::shared_ptr<Context>&, ArgumentsValue& args) -> Value {
        if (args.args.empty()) {
          throw std::runtime_error("tojson expects a value");
        }
        std::int64_t indent = -1;
        for (const auto& [name, value] : args.kwargs) {
          if (name == "indent") {
            indent = value.get<std::int64_t>();
          } else {
            throw std::runtime_error("unknown tojson argument " + name);
          }
        }
        // Convert minja's insertion-ordered JSON into a sorted map.
        // Only the Infire path escapes HTML-sensitive characters.
        const auto sorted =
            nlohmann::json::parse(args.args.front().dump(-1, /*to_json=*/true));
        return {absl::StrReplaceAll(sorted.dump(static_cast<int>(indent)),
                                    {{"<", "\\u003c"},
                                     {">", "\\u003e"},
                                     {"&", "\\u0026"},
                                     {"'", "\\u0027"}})};
      });
}

// Macro bindings capture their defining context. Drop all per-render
// bindings on both success and failure to break that ownership cycle.
class RenderContext final : public Context {
 public:
  RenderContext() : Context(Value::object(), Context::builtins()) {}

  void ClearBindings() { values_ = Value(); }

  // minja checks a variable before calling it, but its error only reports
  // the null value. Keep the lookup name for Infire's error response.
  bool contains(const Value& key) override {
    const bool found = Context::contains(key);
    missing_ = !found && key.is_string() ? key.get<std::string>() : "";
    return found;
  }

  absl::Status RenderError(std::string_view detail) const {
    constexpr std::string_view marker = " at row ";
    const auto pos = detail.find(marker);
    if (pos == std::string_view::npos) {
      return absl::UnknownError(detail);
    }
    const auto row = detail.substr(pos + marker.size());
    const auto location =
        absl::StrCat(" (in chat:", row.substr(0, row.find(',')), ")");
    if (detail.starts_with("Object is not callable: null") &&
        !missing_.empty()) {
      return absl::UnknownError(absl::StrCat("unknown function: ", missing_,
                                             " is unknown", location));
    }
    // minja wraps std::vector::at's exception with the template location.
    if (detail.starts_with("vector::_M_range_check") ||
        detail.substr(0, pos) == "vector") {
      return absl::UnknownError(absl::StrCat("undefined value", location));
    }
    return absl::UnknownError(detail);
  }

 private:
  std::string missing_;
};

void RegisterFilters(Context& context) {
  const auto add = [&context](const std::string& name,
                              const std::vector<std::string>& parameters,
                              const auto& function) {
    context.set(name, minja::simple_function(name, parameters, function));
  };
  add("first", {"items"}, [](const auto&, Value& args) {
    auto& items = args.at("items");
    if (!items.is_array()) {
      throw std::runtime_error("object is not a list");
    }
    return items.empty() ? Value() : items.at(0);
  });
  add("replace", {"text", "old", "new"}, [](const auto&, Value& args) {
    const auto before = args.at("old").get<std::string>();
    const auto after = args.at("new").get<std::string>();
    if (before.empty()) {
      throw std::runtime_error("replace requires a nonempty pattern");
    }
    return Value(absl::StrReplaceAll(args.at("text").get<std::string>(),
                                     {{before, after}}));
  });
  add("length", {"items"}, [](const auto&, Value& args) {
    const auto& items = args.at("items");
    if (!items.is_string()) {
      return Value(static_cast<std::int64_t>(items.size()));
    }
    // Each UTF-8 code point starts with a non-continuation byte.
    const auto text = items.get<std::string>();
    return Value(static_cast<std::int64_t>(std::ranges::count_if(
        text, [](unsigned char ch) { return (ch & 0xc0) != 0x80; })));
  });

  // NormalizeTemplate introduces these calls only in template expressions.
  context.set(
      "__oi_display", Value::callable([](const auto&, ArgumentsValue& args) {
        args.expectArgs("display", {1, 1}, {0, 0});
        const auto& value = args.args.front();
        return value.is_boolean() ? Value(value.get<bool>() ? "true" : "false")
                                  : value;
      }));
  add("__oi_defined", {"name"}, [](const auto& scope, Value& args) {
    return Value(scope->contains(args.at("name")));
  });
  add("__oi_key", {"key", "default"},
      [](const auto&, Value& args) { return args.at("key"); });
}

// Qwen and Llama wrap functions. Qwen's template also observes the order
// of the parameter keys, while Infire sorts keys in the tojson filter.
OrderedJson ToolJson(const Tool& tool, config::ModelType model_type) {
  const bool qwen = config::IsQwen(model_type);
  OrderedJson parameters = OrderedJson::object();
  parameters["type"] = tool.parameters.type;
  if (qwen) {
    parameters["properties"] = tool.parameters.properties;
  }
  if (tool.parameters.required.has_value()) {
    parameters["required"] = *tool.parameters.required;
  }
  if (!qwen) {
    parameters["properties"] = tool.parameters.properties;
  }

  OrderedJson inner = OrderedJson::object();
  inner["name"] = tool.name;
  inner["description"] = tool.description;
  inner["parameters"] = std::move(parameters);

  if (qwen || model_type == config::ModelType::kLlama) {
    OrderedJson wrapped = OrderedJson::object();
    wrapped["type"] = "function";
    wrapped["function"] = std::move(inner);
    return wrapped;
  }
  return inner;
}

/// The `messages` context entry: one map per message.
Value MessagesValue(absl::Span<const Message> messages, bool qwen) {
  Value array = Value::array();
  for (const Message& message : messages) {
    OrderedJson entry = OrderedJson::object();
    entry["role"] = std::string(RoleName(message.role));
    entry["content"] = message.content;
    if (qwen) {
      for (const auto& call : message.tool_calls) {
        entry["tool_calls"].push_back(
            {{"type", "function"},
             {"function",
              {{"name", call.name}, {"arguments", call.arguments}}}});
      }
    }
    array.push_back(Value(entry));
  }
  return array;
}

}  // namespace

std::string_view RoleName(Role role) {
  switch (role) {
    case Role::kSystem:
      return "system";
    case Role::kUser:
      return "user";
    case Role::kAssistant:
      return "assistant";
    case Role::kIpython:
      return "ipython";
    case Role::kTool:
      return "tool";
  }
  return "user";
}

std::optional<Role> RoleFromName(std::string_view name) {
  if (name == "system") {
    return Role::kSystem;
  }
  if (name == "user") {
    return Role::kUser;
  }
  if (name == "assistant") {
    return Role::kAssistant;
  }
  if (name == "ipython") {
    return Role::kIpython;
  }
  if (name == "tool") {
    return Role::kTool;
  }
  return std::nullopt;
}

absl::StatusOr<ChatTemplate> ChatTemplate::Create(
    const std::string& source, std::string bos, config::ModelType model_type) {
  // Transformers trims block whitespace. Infire uses minijinja defaults.
  const bool qwen = config::IsQwen(model_type);
  try {
    // minja retains its own normalized source for error locations.
    auto root = minja::Parser::parse(internal::NormalizeTemplate(source, qwen),
                                     {/*trim_blocks=*/qwen,
                                      /*lstrip_blocks=*/qwen,
                                      /*keep_trailing_newline=*/false});
    return ChatTemplate(std::move(bos), model_type, std::move(root));
  } catch (const std::exception& error) {
    return absl::InvalidArgumentError(error.what());
  }
}

ChatTemplate::ChatTemplate(std::string bos, config::ModelType model_type,
                           std::shared_ptr<minja::TemplateNode> root)
    : bos_(std::move(bos)), model_type_(model_type), root_(std::move(root)) {}

absl::StatusOr<std::string> ChatTemplate::Apply(
    absl::Span<const Message> messages, absl::Span<const Tool> tools,
    std::optional<bool> enable_thinking) const {
  return ApplyWithDate(messages, tools, LocalDateString(), enable_thinking);
}

absl::StatusOr<std::string> ChatTemplate::ApplyWithDate(
    absl::Span<const Message> messages, absl::Span<const Tool> tools,
    std::string_view date_string, std::optional<bool> enable_thinking) const {
  const bool qwen = config::IsQwen(model_type_);
  auto context = std::make_shared<RenderContext>();
  const absl::Cleanup clear = [&context] { context->ClearBindings(); };
  RegisterFilters(*context);
  context->set("bos_token", Value(bos_));
  context->set("add_generation_prompt", Value(true));
  context->set("messages", MessagesValue(messages, qwen));
  context->set("date_string", Value(std::string(date_string)));
  Value functions = tools.empty() ? Value() : Value::array();
  for (const Tool& tool : tools) {
    functions.push_back(Value(ToolJson(tool, model_type_)));
  }
  if (qwen) {
    // minja's default tojson preserves insertion order and adds spaces
    // after separators, as Transformers does.
    context->set("tools", functions);
    if (enable_thinking.has_value()) {
      context->set("enable_thinking", Value(*enable_thinking));
    }
  } else {
    context->set("custom_tools", functions);
    context->set("tojson", ToJsonFilter());
  }

  try {
    return root_->render(context);
  } catch (const std::exception& error) {
    return context->RenderError(error.what());
  }
}

}  // namespace openinfer::chat
