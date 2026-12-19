//! Chat-template fixtures with an injected date.
//!
//! `ChatTemplate::apply` is private and reads the clock (`date_string` is the
//! local date), so a fixture cannot call it directly. The harness recovers the
//! reference render through the public `Prompt::tokenize` route instead: it
//! renders with a byte-level identity tokenizer whose ids decode back to the
//! exact prompt string. It then replaces the current date in that string with
//! a fixed date and asserts the result equals its own render of the same
//! template and context with the fixed date. Only that verified, date-free
//! render is stored.

use infire_model_bundle::ModelType;
use infire_server::schema::{
    ChatTemplate, Message, Prompt, PromptKind, PromptTokenizeError, Tool, ToolCall,
};
use minijinja::{Environment, value::ValueKind};
use serde::Serialize;
use serde_json::json;
use tokenizers::Tokenizer;

use crate::json::J;
use crate::tokenizer::tokenizer_specs;
use crate::util::{HarnessError, Result, read_reference_text};
use crate::{Context, ensure, obj};

const RENDERS_PATH: &str = "chat/renders.json";
const TOOL_CALLS_PATH: &str = "chat/tool_calls.json";
const TEMPLATE_PATH: &str = "infire-server/testdata/chat_template_llama3.jinja";

/// The date every date-dependent render uses. Both implementations inject it
/// into the template context (roadmap M00-T02 risk: date-dependent templates).
pub const FIXED_DATE: &str = "1 January 2000";

/// The date format of `schema.rs::local_time`, copied verbatim.
fn local_time() -> String {
    chrono::Local::now()
        .date_naive()
        .format("%-d %B %C%y")
        .to_string()
}

/// Verbatim copy of the private wrapper in `infire-server/src/schema.rs`
/// (`ChatTemplate::apply`): Llama tools are wrapped, other models get the
/// tools themselves. The behavioural check in `generate` ties this copy to the
/// reference: its renders must equal the reference renders.
#[derive(Serialize)]
struct ToolWrapper<'a> {
    r#type: &'static str,
    function: &'a Tool,
}

/// Verbatim copy of the private context struct of `ChatTemplate::apply`.
#[derive(Serialize)]
struct ChatTemplateInputs<'a, T: Serialize> {
    bos_token: &'a str,
    add_generation_prompt: bool,
    messages: &'a [Message],
    date_string: &'a str,
    custom_tools: Option<&'a [T]>,
}

/// The context construction of `ChatTemplate::apply`, with `date_string`
/// injected instead of read from the clock.
fn render_with_date(
    jinja: &Environment<'static>,
    bos: &str,
    model_type: ModelType,
    messages: &[Message],
    tools: &[Tool],
    date_string: &str,
) -> std::result::Result<String, minijinja::Error> {
    let template = jinja.get_template("chat")?;

    if !tools.is_empty() {
        if let ModelType::Llama = model_type {
            let custom_tools = tools
                .iter()
                .map(|t| ToolWrapper {
                    r#type: "function",
                    function: t,
                })
                .collect::<Vec<_>>();

            return template.render(ChatTemplateInputs {
                bos_token: bos,
                add_generation_prompt: true,
                messages,
                date_string,
                custom_tools: Some(&custom_tools),
            });
        }
    }

    template.render(ChatTemplateInputs {
        bos_token: bos,
        add_generation_prompt: true,
        messages,
        date_string,
        custom_tools: (!tools.is_empty()).then_some(tools.as_ref()),
    })
}

/// `ChatTemplate::new` environment setup, copied verbatim.
fn environment(template: &str) -> std::result::Result<Environment<'static>, minijinja::Error> {
    let mut jinja = Environment::new();

    if template.contains(".get(") {
        jinja.set_unknown_method_callback(|_state, value, method, args| {
            if value.kind() == ValueKind::Map && method == "get" {
                return value.get_item(&args[0]);
            }

            Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))
        });
    }

    jinja.add_template_owned("chat", template.to_string())?;
    Ok(jinja)
}

/// GPT-2 byte-level alphabet: every byte maps to one printable character.
fn byte_to_unicode() -> Vec<char> {
    let mut alphabet = Vec::new();
    let mut extra = 0;
    for byte in 0u32..256 {
        if (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte)
        {
            alphabet.push(char::from_u32(byte).unwrap());
        } else {
            alphabet.push(char::from_u32(256 + extra).unwrap());
            extra += 1;
        }
    }
    alphabet
}

/// A tokenizer with one token per byte, so `decode(encode(text)) == text` for
/// every UTF-8 string. Built in memory; it is not a model tokenizer.
pub fn byte_identity_tokenizer() -> Result<Tokenizer> {
    let alphabet = byte_to_unicode();
    ensure!(alphabet[32] == 'Ġ', "byte-level alphabet mismatch");
    let vocab: serde_json::Map<String, serde_json::Value> = alphabet
        .iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::Value::from(id as u32)))
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": []
        }
    });
    let tokenizer = Tokenizer::from_bytes(serde_json::to_string(&json).unwrap())
        .map_err(|err| HarnessError(format!("byte identity tokenizer: {err}")))?;
    for probe in [
        "hello world",
        "<|begin_of_text|>{{ x }}",
        "你好 🌍 café\t\n\u{1}",
        FIXED_DATE,
    ] {
        let ids = tokenizer
            .encode_fast(probe, false)
            .map_err(|err| HarnessError(format!("byte identity tokenizer: {err}")))?
            .get_ids()
            .to_vec();
        let decoded = tokenizer
            .decode(&ids, false)
            .map_err(|err| HarnessError(format!("byte identity tokenizer: {err}")))?;
        ensure!(
            decoded == probe && ids.len() == probe.len(),
            "byte identity tokenizer does not round-trip {probe:?}"
        );
    }
    Ok(tokenizer)
}

/// The reference's render of a chat prompt, recovered from `Prompt::tokenize`.
fn reference_render(
    chat_template: &ChatTemplate<'_>,
    tokenizer: &Tokenizer,
    messages: Vec<Message>,
    tools: Vec<Tool>,
) -> std::result::Result<String, String> {
    let prompt = Prompt {
        prompt: PromptKind::Chat { messages, tools },
        ..Prompt::default()
    };
    match prompt.tokenize(chat_template, tokenizer, None) {
        Ok(ids) => tokenizer
            .decode(&ids, false)
            .map_err(|err| format!("decoding the rendered prompt failed: {err}")),
        // The byte identity tokenizer never drops a byte, so an empty
        // encoding means the template rendered the empty string (minijinja's
        // default undefined behaviour is lenient).
        Err(PromptTokenizeError::EmptyPrompt) => Ok(String::new()),
        Err(PromptTokenizeError::Processing(message)) => Err(message),
        Err(other) => Err(format!("unexpected tokenize error: {other:?}")),
    }
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    let source_text = read_reference_text(&ctx.reference_dir, TEMPLATE_PATH)?;
    let testdata_template = source_text.clone();
    // The reference file must be the template the e2e tests use.
    ensure!(
        testdata_template.contains("set date_string = \"14 Jan 2026\""),
        "the reference test template overrides date_string; update the chat generator if that changed"
    );

    let templates: Vec<(&str, String, &str)> = vec![
        ("testdata_llama3", testdata_template.clone(), "infire/infire-server/testdata/chat_template_llama3.jinja"),
        (
            "context_dump",
            "{{ {\"bos_token\": bos_token, \"add_generation_prompt\": add_generation_prompt, \
             \"date_string\": date_string, \"messages\": messages, \
             \"custom_tools\": custom_tools if custom_tools is defined else none} | tojson(indent=2) }}\
             |bos={{ bos_token }}|gen={{ add_generation_prompt }}|date={{ date_string }}".to_string(),
            "harness",
        ),
        ("date_only", "date={{ date_string }}".to_string(), "harness"),
        (
            "get_method",
            "{% for m in messages %}{{ m.get('role') }}:{{ m.get('content') | trim }};{% endfor %}\
             missing={{ (messages | first).get('missing', 'default') if messages else 'no-messages' }}".to_string(),
            "harness",
        ),
        ("get_on_string", "{{ bos_token.get('x') }}".to_string(), "harness"),
        ("undefined_variable", "{{ undefined_variable }}".to_string(), "harness"),
        ("index_out_of_range", "{{ messages[5]['content'] }}".to_string(), "harness"),
        (
            "trim_loop",
            "[{%- for m in messages -%}{{ m['content'] | trim }}<{{ m.role }}>{% if not loop.last %}, {% endif %}{%- endfor -%}]".to_string(),
            "harness",
        ),
        (
            "mistral_like",
            "{{ bos_token }}{% for message in messages %}{% if message.role == 'user' %}[INST] {{ message['content'] }}[/INST]\
             {% elif message.role == 'assistant' %} {{ message['content'] }} </s>\
             {% elif message.role == 'system' %} [SYS] {{ message['content'] | trim }} [/SYS] \
             {% else %}{{ message['content'] }}{% endif %}{% endfor %}\
             {% if add_generation_prompt %}{{ bos_token }}{% endif %}".to_string(),
            "harness",
        ),
        (
            "tools_json",
            "TOOLS={{ (custom_tools | tojson(indent=4)) if custom_tools is defined else 'none' }}".to_string(),
            "harness",
        ),
        ("raise_exception", "{{ raise_exception('boom') }}".to_string(), "harness"),
        ("syntax_error", "{% if %}".to_string(), "harness"),
        (
            "conditional_tools",
            "{%- if custom_tools is defined -%}tools={{ custom_tools | length }}\
             {%- if tools is defined -%}+tools{% endif -%}\
             {%- else -%}no-tools{%- endif -%}".to_string(),
            "harness",
        ),
        (
            "loop_index",
            "{% for m in messages %}{{ loop.index }}{{ loop.index0 }}{{ loop.first }}{{ loop.last }}:{{ m.role }} {% endfor %}".to_string(),
            "harness",
        ),
        (
            "filters",
            "{{ messages | length }}|{{ bos_token | upper }}|{{ messages | map(attribute='role') | join(',') }}|{{ (messages | length) * 7 }}|\
             {% for m in messages %}{{ m['content'] | length }},{% endfor %}|{{ bos_token | replace('<', '{') }}".to_string(),
            "harness",
        ),
        (
            "whitespace_control",
            "{%- if messages -%}\n  {%- for m in messages -%}\n    <{{ m['role'] }}>\n      {{ m['content'] }}\n    </{{ m['role'] }}>\n  {%- endfor -%}\n{%- endif -%}".to_string(),
            "harness",
        ),
    ];

    let byte_tokenizer = byte_identity_tokenizer()?;
    let combinations = combinations();

    let mut template_rows = Vec::new();
    let mut cases = Vec::new();
    let mut verified = 0;
    let mut today = local_time();
    for (name, source, origin) in &templates {
        let row = obj! {
            "name" => *name,
            "origin" => *origin,
            "uses_get" => source.contains(".get("),
            "overrides_date" => source.contains("set date_string"),
        };
        // A template that does not parse is rejected by ChatTemplate::new.
        if let Err(err) = ChatTemplate::new(
            source.clone(),
            "<|begin_of_text|>".to_string(),
            ModelType::Llama,
        ) {
            template_rows.push(merge(row, obj! {"parse_error" => err.to_string()}));
            cases.push(obj! {
                "template" => *name,
                "messages" => J::Null,
                "tools" => J::Null,
                "model_type" => J::Null,
                "bos_token" => J::Null,
                "ok" => false,
                "stage" => "ChatTemplate::new",
                "error" => err.to_string(),
            });
            continue;
        }
        template_rows.push(row);

        for model_type in [
            ModelType::Llama,
            ModelType::Llama4Text,
            ModelType::Mistral,
            ModelType::KimiK2,
        ] {
            let reference_template = ChatTemplate::new(source.clone(), "<|begin_of_text|>".to_string(), model_type)
                .map_err(|err| HarnessError(format!("{name}: {err}")))?;
            let harness_template = environment(source).map_err(|err| HarnessError(format!("{name}: {err}")))?;

            for (messages_name, messages, tools_name, tools) in &combinations {
                    // Skip every model type but Llama for templates that do
                    // not look at tools: the render cannot differ.
                    if !source.contains("tools") && model_type != ModelType::Llama {
                        continue;
                    }
                    let owned_messages = messages_of(messages);
                    let owned_tools = tools_of(tools);
                    let reference = reference_render(
                        &reference_template,
                        &byte_tokenizer,
                        messages_of(messages),
                        tools_of(tools),
                    );
                    let fixed = render_with_date(
                        &harness_template,
                        "<|begin_of_text|>",
                        model_type,
                        &owned_messages,
                        &owned_tools,
                        FIXED_DATE,
                    );
                    let case = match (&reference, &fixed) {
                        (Ok(rendered), Ok(expected)) => {
                            // The clock may tick past midnight between the two
                            // renders; re-read it for the substitution.
                            if !rendered.contains(&today) {
                                today = local_time();
                            }
                            let occurrences = rendered.matches(&today).count();
                            let normalized = rendered.replace(&today, FIXED_DATE);
                            ensure!(
                                normalized == *expected,
                                "chat render mismatch for template {name}, messages {messages_name}, tools {tools_name}, {model_type:?}:\nreference: {normalized:?}\nharness:   {expected:?}"
                            );
                            let uses_date = occurrences > 0 || source.contains("set date_string");
                            ensure!(
                                uses_date == source.contains("date_string"),
                                "template {name} uses date_string but today's date does not occur in its render"
                            );
                            verified += 1;
                            obj! {
                                "template" => *name,
                                "messages" => *messages_name,
                                "tools" => *tools_name,
                                "model_type" => format!("{model_type:?}"),
                                "bos_token" => "<|begin_of_text|>",
                                "ok" => true,
                                "render" => expected,
                                "uses_date" => uses_date,
                            }
                        }
                        (Err(message), Ok(unexpected)) => {
                            return Err(HarnessError(format!(
                                "reference render failed but the harness render succeeded for {name}/{messages_name}/{tools_name}: {message} vs {unexpected:?}"
                            )));
                        }
                        (Ok(rendered), Err(err)) => {
                            return Err(HarnessError(format!(
                                "harness render failed but the reference render succeeded for {name}/{messages_name}/{tools_name}: {err} vs {rendered:?}"
                            )));
                        }
                        (Err(reference_message), Err(harness_error)) => {
                            // Error texts carry positions and wording of
                            // minijinja; only the fact must agree.
                            obj! {
                                "template" => *name,
                                "messages" => *messages_name,
                                "tools" => *tools_name,
                                "model_type" => format!("{model_type:?}"),
                                "bos_token" => "<|begin_of_text|>",
                                "ok" => false,
                                "stage" => "Prompt::tokenize",
                                "error" => reference_message,
                                "harness_error" => harness_error.to_string(),
                            }
                        }
                    };
                    cases.push(case);
            }
        }
    }

    // Every tokenizer available to the harness encodes a few renders, so the
    // chat-to-prompt route is covered end to end (Prompt::tokenize ids).
    let mut tokenized = Vec::new();
    for spec in tokenizer_specs(ctx) {
        let mut raw = Tokenizer::from_file(&spec.path).map_err(|err| HarnessError(format!("{}: {err}", spec.name)))?;
        raw.set_encode_special_tokens(false);
        let chat_template = ChatTemplate::new(testdata_template.clone(), "<|begin_of_text|>".to_string(), ModelType::Llama)
            .map_err(|err| HarnessError(format!("testdata template: {err}")))?;
        for (messages_name, messages, tools_name, tools) in &combinations {
            {
                let prompt = Prompt {
                    prompt: PromptKind::Chat {
                        messages: messages_of(messages),
                        tools: tools_of(tools),
                    },
                    ..Prompt::default()
                };
                let outcome = match prompt.tokenize(&chat_template, &raw, None) {
                    Ok(ids) => {
                        let text = raw.decode(&ids, false).unwrap_or_default();
                        obj! {"ok" => true, "ids" => ids, "text" => text}
                    }
                    Err(err) => obj! {"ok" => false, "error" => format!("{err:?}"), "client_message" => err.client_message()},
                };
                tokenized.push(obj! {
                    "tokenizer" => spec.name.as_str(),
                    "template" => "testdata_llama3",
                    "messages" => *messages_name,
                    "tools" => *tools_name,
                    "outcome" => outcome,
                });
            }
        }
    }

    let case_count = cases.len();
    let renders = J::obj(vec![
        ("schema".into(), J::str("infire.golden.chat.renders/1")),
        (
            "source".into(),
            J::str("infire/infire-server/src/schema.rs (ChatTemplate, Prompt::tokenize)"),
        ),
        ("provenance".into(), J::str("public_api")),
        ("fixed_date".into(), J::str(FIXED_DATE)),
        (
            "semantics".into(),
            obj! {
                "templates" => "The reference's testdata template (which overrides date_string itself) plus harness-written templates covering every context input: bos_token, add_generation_prompt, messages, date_string, custom_tools, the `.get` unknown-method callback, filters, loops, whitespace control and error paths.",
                "message_sets / tool_sets" => "Inputs referenced by name in the cases.",
                "cases" => "One render per (template, messages, tools, model_type) with bos_token <|begin_of_text|>. `render` is the prompt string the reference produces, with date_string replaced by fixed_date. Templates that never look at tools are only combined with model_type Llama, because the other model types differ only in how tools are wrapped.",
                "provenance" => "Every `render` was checked against the reference at generation time: Prompt::tokenize (the only public route to ChatTemplate::apply) encoded the reference's render with a byte-level identity tokenizer; after replacing the current local date with fixed_date it equalled the stored render byte for byte.",
                "ok false" => "stage ChatTemplate::new: the template does not parse (error text recorded). stage Prompt::tokenize: the template renders an error; `error` is the reference's Processing message (minijinja wording, documentation only) and `harness_error` the harness render's message. The C++ port must fail on the same cases.",
                "custom_tools" => "Llama wraps every tool as {\"type\": \"function\", \"function\": tool}; Llama4Text, Mistral and KimiK2 pass the tools unchanged; with no tools custom_tools is undefined.",
                "tokenized" => "Prompt::tokenize ids of the testdata template with every available tokenizer (special tokens ignored), the exact prompt ids the reference scheduler would receive.",
                "observed_undefined" => "minijinja's default undefined behaviour is lenient in the reference's setup: an undefined variable renders as the empty string (templates undefined_variable), and a prompt that renders to nothing is rejected by Prompt::tokenize with EmptyPrompt. Indexing past the end of a list is still an error (index_out_of_range).",
                "observed_none" => "custom_tools is None without tools and minijinja treats that none value as defined: `custom_tools is defined` is true and `custom_tools | length` fails (conditional_tools). Templates must test `custom_tools is not none` or use `tools`, which is undefined unless the template defines it from custom_tools.",
                "observed_raise_exception" => "raise_exception is not registered in the reference's minijinja Environment (the call fails with `unknown function`), so the testdata template's own error branch for tools without a user message reports that unknown function instead of its message.",
                "observed_tojson" => "tojson emits object keys in sorted order and minijinja sorts the keys of dict literals; the context_dump renders show the exact serialization the C++ template engine must produce.",
                "observed_get" => "The `.get` callback registered for templates containing `.get(` returns the item or undefined and ignores a default argument: `messages[0].get('missing', 'default')` renders as the empty string.",
            },
        ),
        ("templates".into(), J::Arr(template_rows)),
        (
            "template_sources".into(),
            J::Arr(templates.iter().map(|(name, source, _)| obj! {"name" => *name, "source" => source.as_str()}).collect()),
        ),
        ("message_sets".into(), J::Arr(message_sets().into_iter().map(|(name, set)| obj! {"name" => name, "messages" => value_to_j(&set)}).collect())),
        ("tool_sets".into(), J::Arr(tool_sets().into_iter().map(|(name, set)| obj! {"name" => name, "tools" => value_to_j(&set)}).collect())),
        ("model_types".into(), vec!["Llama", "Llama4Text", "Mistral", "KimiK2"].into()),
        ("verified_renders".into(), J::U64(verified as u64)),
        ("cases".into(), J::Arr(cases)),
        ("tokenized".into(), J::Arr(tokenized)),
    ]);
    ctx.fixtures.add(RENDERS_PATH, &renders)?;
    ctx.fixtures.note(RENDERS_PATH, "templates", templates.len());
    ctx.fixtures.note(RENDERS_PATH, "cases", case_count);
    ctx.fixtures.note(RENDERS_PATH, "verified_renders", verified);
    generate_tool_calls(ctx)
}

fn merge(mut base: J, extra: J) -> J {
    if let (J::Obj(base), J::Obj(extra)) = (&mut base, extra) {
        base.extend(extra);
    }
    base
}

fn value_to_j(value: &Json) -> J {
    crate::tokenizer::value_to_j(value)
}

/// Message and tool sets are stored as JSON and deserialized where used,
/// because the reference's `Message` and `Tool` are not `Clone`.
pub type Json = serde_json::Value;

/// Every (messages set, tool set) pair.
fn combinations() -> Vec<(&'static str, Json, &'static str, Json)> {
    let mut out = Vec::new();
    for (messages_name, messages) in message_sets() {
        for (tools_name, tools) in tool_sets() {
            out.push((messages_name, messages.clone(), tools_name, tools));
        }
    }
    out
}

fn messages_of(messages: &Json) -> Vec<Message> {
    serde_json::from_value(messages.clone()).expect("message set")
}

fn tools_of(tools: &Json) -> Vec<Tool> {
    serde_json::from_value(tools.clone()).expect("tool set")
}

fn message_sets() -> Vec<(&'static str, Json)> {
    let user = |content: &str| json!({"role": "user", "content": content});
    let system = |content: &str| json!({"role": "system", "content": content});
    let assistant = |content: &str| json!({"role": "assistant", "content": content});
    vec![
        (
            "single_user",
            json!([user("What's the weather in Strasbourg, France?")]),
        ),
        (
            "system_user",
            json!([
                system("You are a helpful assistant."),
                user("Who won the world series in 2020?")
            ]),
        ),
        (
            "multi_turn",
            json!([
                system("Only answer with emojis"),
                user("How to go from Beijing to NY?"),
                assistant("🛫️🗺️🛬️🗼️🛫️✈️🗺️🇺🇸"),
                user("Thanks! And from Paris?"),
                assistant("🛫️🗼️🛬️")
            ]),
        ),
        (
            "assistant_last",
            json!([user("Hello"), assistant("Hi there! How can I help you today?")]),
        ),
        (
            "all_roles",
            json!([
                system("You can run code."),
                user("Compute 2 + 2."),
                assistant("Running it."),
                {"role": "ipython", "content": "print(2 + 2)"},
                {"role": "tool", "content": "4"},
                user("Thanks.")
            ]),
        ),
        (
            "whitespace_content",
            json!([
                user("  leading and trailing spaces  "),
                system("\n\nnewlines\n\n\ttabs\t"),
                assistant(" ")
            ]),
        ),
        ("empty_content", json!([user(""), system("")])),
        ("no_messages", json!([])),
        (
            "unicode_content",
            json!([
                user("你好，世界！ 🌍 Привет"),
                assistant("Réponse naïve : café ☕"),
                user("مرحبا بالعالم")
            ]),
        ),
        (
            "template_like_content",
            json!([
                user("{{ not a variable }} {% raw %}{% endraw %} {{ messages }}"),
                assistant("{# comment #} {{ 1 + 1 }} \"quotes\" \n backslash \\")
            ]),
        ),
        (
            "json_like_content",
            json!([user(
                r#"{"name": "get_weather", "parameters": {"city": "Paris", "n": [1, 2.5, null, true]}}"#
            )]),
        ),
        (
            "long_content",
            json!([user(
                "The quick brown fox jumps over the lazy dog. ".repeat(40).trim()
            )]),
        ),
    ]
}

fn tool_sets() -> Vec<(&'static str, Json)> {
    let weather = json!({
        "name": "getWeather",
        "description": "Return the weather for a latitude and longitude",
        "parameters": {
            "type": "object",
            "properties": {
                "latitude": {"type": "string", "description": "The latitude for the given location"},
                "longitude": {"type": "string", "description": "The longitude for the given location"}
            },
            "required": ["latitude", "longitude"]
        }
    });
    vec![
        ("no_tools", json!([])),
        ("one_tool", json!([weather.clone()])),
        (
            "two_tools",
            json!([
                json!({
                    "name": "getWeather",
                    "description": "Return the weather for a latitude and longitude",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "latitude": {"type": "string", "description": "The latitude for the given location"},
                            "longitude": {"type": "string", "description": "The longitude for the given location"}
                        }
                    }
                }),
                json!({
                    "name": "getTime",
                    "description": "Return the local time",
                    "parameters": {"type": "object", "required": [], "properties": {"tz": {"type": "string"}}}
                })
            ]),
        ),
        ("weather_required", json!([weather])),
    ]
}

/// `ChatTemplate::extract_tool_calls` for every model type.
fn generate_tool_calls(ctx: &mut Context) -> Result<()> {
    let responses: &[(&str, &str)] = &[
        ("single_object", r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#),
        ("array_of_two", r#"[{"name": "a", "parameters": {}}, {"name": "b", "parameters": {"x": 1}}]"#),
        ("empty_array", "[]"),
        ("plain_text", "The weather is nice today."),
        ("object_in_prose", r#"Sure! {"name": "get_weather", "parameters": {"city": "Paris"}} done"#),
        ("missing_parameters", r#"{"name": "get_weather"}"#),
        ("null_parameters", r#"{"name": "get_weather", "parameters": null}"#),
        ("extra_fields", r#"{"name": "get_weather", "parameters": {"city": "Paris"}, "id": "call_1", "type": "function"}"#),
        ("nested_parameters", r#"{"name": "f", "parameters": {"a": [1, {"b": null}], "c": {"d": "e"}}}"#),
        ("unicode", r#"{"name": "obtener_el_tiempo", "parameters": {"ville": "Strasbourg", " Unités": "°C"}}"#),
        ("array_of_one", r#"[{"name": "solo", "parameters": {"k": "v"}}]"#),
        ("empty_string", ""),
        ("whitespace", "  \n "),
        ("number", "42"),
        ("array_of_arrays", r#"[[{"name": "x", "parameters": {}}]]"#),
        ("name_not_string", r#"{"name": 5, "parameters": {}}"#),
    ];
    let mut cases = Vec::new();
    for (name, response) in responses {
        let mut by_model = Vec::new();
        for model_type in [
            ModelType::Llama,
            ModelType::Llama4Text,
            ModelType::Mistral,
            ModelType::KimiK2,
        ] {
            let template = ChatTemplate::new("{{ bos_token }}".to_string(), "<s>".to_string(), model_type)
                .map_err(|err| HarnessError(format!("tool call template: {err}")))?;
            let calls: Vec<String> = template
                .extract_tool_calls(response)
                .iter()
                .map(|call: &ToolCall| serde_json::to_string(call).unwrap())
                .collect();
            by_model.push((format!("{model_type:?}"), J::Arr(calls.into_iter().map(J::Str).collect())));
        }
        cases.push(obj! {
            "name" => *name,
            "response" => *response,
            "tool_calls_by_model_type" => J::Obj(by_model),
        });
    }
    let count = cases.len();
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.chat.tool_calls/1")),
        ("source".into(), J::str("infire/infire-server/src/schema.rs::ChatTemplate::extract_tool_calls")),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "cases" => "ChatTemplate::extract_tool_calls(response) for each model type. Llama parses the whole response as one ToolCall, Llama4Text as a JSON array of ToolCalls, Mistral and KimiK2 never extract anything. A failed parse yields no calls.",
                "tool_calls" => "serde_json serialization of each ToolCall: {\"name\": …, \"parameters\": …} in struct field order.",
            },
        ),
        ("cases".into(), J::Arr(cases)),
    ]);
    ctx.fixtures.add(TOOL_CALLS_PATH, &fixture)?;
    ctx.fixtures.note(TOOL_CALLS_PATH, "cases", count);
    Ok(())
}
