#include "openinfer/chat/chat_template.h"

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"

namespace openinfer::chat {
namespace {

using config::ModelType;

constexpr std::string_view kFixedDate = "1 January 2000";

Tool WeatherTool() {
  Tool tool;
  tool.name = "getWeather";
  tool.description = "Return the weather for a latitude and longitude";
  tool.parameters.type = "object";
  tool.parameters.required = std::vector<std::string>{"latitude", "longitude"};
  tool.parameters.properties =
      nlohmann::json{{"latitude", "string"}, {"longitude", "string"}};
  return tool;
}

std::vector<Message> SingleUser() {
  return {Message{Role::kUser, "What's the weather in Strasbourg, France?"}};
}

}  // namespace

TEST(ChatTemplateTest, InvalidTemplateIsRejectedAtCreate) {
  // Ported from schema.rs's ChatTemplate::new error path (the golden
  // fixture's syntax_error case).
  auto broken = ChatTemplate::Create("{% if %}", "<s>", ModelType::kLlama);
  ASSERT_FALSE(broken.ok());
  EXPECT_EQ(broken.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(ChatTemplateTest, RendersBosTokenAndMessages) {
  auto created = ChatTemplate::Create(
      "{{ bos_token }}{% for m in messages %}[{{ m.role }}] {{ m['content'] }}"
      "{% endfor %}",
      "<s>", ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, "<s>[user] What's the weather in Strasbourg, France?");
}

TEST(ChatTemplateTest, QwenFunctionsAndThinkingWithoutExternalFiles) {
  const auto tmpl = ChatTemplate::Create(
      "{% set tool = tools | first %}\n"
      "{{ tool.function.name | replace('get', '') }}:"
      "{{ messages[0].content | length }}:"
      "{% if enable_thinking is defined %}{{ enable_thinking }}{% endif %}",
      "", ModelType::kQwen3);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  const std::vector<Message> messages = {Message{Role::kUser, "天☀"}};
  const std::vector<Tool> tools = {WeatherTool()};
  EXPECT_EQ(tmpl->Apply(messages, tools).value(), "Weather:2:");
  EXPECT_EQ(tmpl->Apply(messages, tools, false).value(), "Weather:2:false");
  EXPECT_EQ(tmpl->Apply(messages, tools, true).value(), "Weather:2:true");
}

TEST(ChatTemplateTest, DateUsesTheLocalFormat) {
  auto created =
      ChatTemplate::Create("date={{ date_string }}", "<s>", ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  // The format is `%-d %B %C%y`: an unpadded day, the English month name
  // and the four-digit year spelled century then two-digit year.
  auto rendered = created->ApplyWithDate(SingleUser(), {}, "7 June 1998");
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, "date=7 June 1998");
}

TEST(ChatTemplateTest, CustomToolsBoundToNoneIsDefined) {
  // The reference binds custom_tools to none without tools, and minijinja
  // counts that as defined even when there are no tools.
  // `| length` on none then fails, exactly like the golden fixture's
  // conditional_tools case.
  auto created = ChatTemplate::Create(
      "{%- if custom_tools is defined -%}"
      "tools={{ custom_tools | length }}"
      "{%- else -%}no-tools{%- endif -%}",
      "<s>", ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto without_tools = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_FALSE(without_tools.ok());

  const auto rendered =
      created->ApplyWithDate(SingleUser(), {WeatherTool()}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, "tools=1");
}

TEST(ChatTemplateTest, UndefinedVariableIsNotDefined) {
  auto created = ChatTemplate::Create(
      "{%- if undefined_variable is defined -%}defined"
      "{%- else -%}missing{%- endif -%}",
      "<s>", ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, "missing");
}

TEST(ChatTemplateTest, GetIgnoresItsDefaultArgument) {
  // The reference's unknown-method callback implements `.get` as
  // `get_item(args[0])`: a missing key renders as the empty string and a
  // default argument is ignored.
  auto created = ChatTemplate::Create(
      "{% for m in messages %}{{ m.get('role') }}/"
      "{{ m.get('missing', 'default') }};{% endfor %}",
      "<s>", ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, "user/;");
}

TEST(ChatTemplateTest, GetOnAStringIsAnError) {
  // On a non-map the reference's callback yields UnknownMethod; the golden
  // fixture's get_on_string case must fail.
  auto created = ChatTemplate::Create("{{ bos_token.get('x') }}", "<s>",
                                      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_FALSE(rendered.ok());
}

TEST(ChatTemplateTest, TojsonSortsKeysAndEscapesHtml) {
  auto created = ChatTemplate::Create(
      R"({{ {"z": 1, "a": "<b>'&"} | tojson }}|{{ messages | tojson }})", "<s>",
      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered,
            "{\"a\":\"\\u003cb\\u003e\\u0027\\u0026\",\"z\":1}"
            "|[{\"content\":\"What\\u0027s the weather in Strasbourg, "
            "France?\",\"role\":\"user\"}]");
}

TEST(ChatTemplateTest, TojsonIndents) {
  auto created = ChatTemplate::Create(
      R"({{ {"b": 1, "a": [true, null]} | tojson(indent=2) }})", "<s>",
      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered,
            "{\n  \"a\": [\n    true,\n    null\n  ],\n  \"b\": 1\n}");
}

TEST(ChatTemplateTest, LlamaWrapsToolsOthersDoNot) {
  const std::string source =
      "TOOLS={{ custom_tools | tojson if custom_tools is not none else '' }}";
  for (const auto& [model_type, expected] :
       std::vector<std::pair<ModelType, std::string>>{
           {ModelType::kLlama,
            "TOOLS=[{\"function\":{\"description\":\"Return the weather "
            "for a latitude and longitude\",\"name\":\"getWeather\","
            "\"parameters\":{\"properties\":{\"latitude\":\"string\","
            "\"longitude\":\"string\"},\"required\":[\"latitude\","
            "\"longitude\"],\"type\":\"object\"}},\"type\":\"function\"}]"},
           {ModelType::kLlama4Text,
            "TOOLS=[{\"description\":\"Return the weather for a latitude "
            "and longitude\",\"name\":\"getWeather\",\"parameters\":"
            "{\"properties\":{\"latitude\":\"string\",\"longitude\":"
            "\"string\"},\"required\":[\"latitude\",\"longitude\"],"
            "\"type\":\"object\"}}]"},
           {ModelType::kMistral,
            "TOOLS=[{\"description\":\"Return the weather for a latitude "
            "and longitude\",\"name\":\"getWeather\",\"parameters\":"
            "{\"properties\":{\"latitude\":\"string\",\"longitude\":"
            "\"string\"},\"required\":[\"latitude\",\"longitude\"],"
            "\"type\":\"object\"}}]"},
           {ModelType::kKimiK2,
            "TOOLS=[{\"description\":\"Return the weather for a latitude "
            "and longitude\",\"name\":\"getWeather\",\"parameters\":"
            "{\"properties\":{\"latitude\":\"string\",\"longitude\":"
            "\"string\"},\"required\":[\"latitude\",\"longitude\"],"
            "\"type\":\"object\"}}]"}}) {
    auto created = ChatTemplate::Create(source, "<s>", model_type);
    ASSERT_TRUE(created.ok()) << created.status();

    auto rendered =
        created->ApplyWithDate(SingleUser(), {WeatherTool()}, kFixedDate);
    ASSERT_TRUE(rendered.ok()) << rendered.status();
    EXPECT_EQ(*rendered, expected) << config::ModelTypeDebugName(model_type);
  }
}

TEST(ChatTemplateTest, UnregisteredFunctionIsARenderError) {
  auto created = ChatTemplate::Create("{{ missing_function() }}", "<s>",
                                      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_FALSE(rendered.ok());
  EXPECT_NE(rendered.status().message().find("missing_function"),
            std::string::npos)
      << rendered.status().message();
}

TEST(ChatTemplateTest, IndexPastTheEndIsARenderError) {
  auto created = ChatTemplate::Create("{{ messages[5]['content'] }}", "<s>",
                                      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
  ASSERT_FALSE(rendered.ok());
}

TEST(ChatTemplateTest, OnlyTemplateExpressionsAreAdapted) {
  const auto tmpl = ChatTemplate::Create(
      R"jinja({# {{ ignored }} #} True - {{- "False }} a.get('x') is defined" -}}
        {{ messages[0].content }}|{{ true ~ '/' ~ false }})jinja",
      "", ModelType::kLlama);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  const std::string content = "True {{ a.get('x') }} False";
  const auto rendered = tmpl->Apply({Message{Role::kUser, content}}, {});
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered,
            " True -False }} a.get('x') is defined" + content + "|true/false");
}

TEST(ChatTemplateTest, NestedGetAndBoundNone) {
  const auto tmpl = ChatTemplate::Create(
      "{% set v = none %}{{ v is defined }}:{{ absent is not defined }}:"
      "{{ messages[0].get('missing', messages[0].get('role')) }}",
      "", ModelType::kLlama);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  EXPECT_EQ(tmpl->Apply(SingleUser(), {}).value(), "true:true:");
}

TEST(ChatTemplateTest, ConcatenationKeepsConditionalScope) {
  const auto tmpl = ChatTemplate::Create(
      "{{ 'prefix:' ~ bos_token if messages else 'empty' }}", "bos",
      ModelType::kLlama);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  EXPECT_EQ(tmpl->Apply({}, {}).value(), "empty");
  EXPECT_EQ(tmpl->Apply(SingleUser(), {}).value(), "prefix:bos");
}

TEST(ChatTemplateTest, MacroScopeIsReleasedAfterErrors) {
  const auto tmpl = ChatTemplate::Create(
      "{% macro reply(text) %}{{ text }}{% endmacro %}"
      "{% if messages %}{{ reply(messages[0].content) }}"
      "{% else %}{{ unknown() }}{% endif %}",
      "", ModelType::kQwen3);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  EXPECT_FALSE(tmpl->Apply({}, {}).ok());
  EXPECT_EQ(tmpl->Apply(SingleUser(), {}).value(), SingleUser()[0].content);
}

TEST(ChatTemplateTest, ApplyIsReentrantAcrossThreads) {
  auto created = ChatTemplate::Create(
      "{{ bos_token }}{% for m in messages %}{{ m.role }}{% endfor %}", "<s>",
      ModelType::kLlama);
  ASSERT_TRUE(created.ok()) << created.status();

  std::vector<std::thread> threads;
  threads.reserve(4);
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&created] {
      for (int i = 0; i < 64; ++i) {
        auto rendered = created->ApplyWithDate(SingleUser(), {}, kFixedDate);
        ASSERT_TRUE(rendered.ok()) << rendered.status();
        ASSERT_EQ(*rendered, "<s>user");
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

}  // namespace openinfer::chat
