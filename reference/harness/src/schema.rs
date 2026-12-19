//! Request-schema fixtures through the public API of `infire_server::schema`
//! and `infire_server::sse`: `Prompt` parsing, `Prompt::tokenize` outcomes,
//! response and SSE shapes, and the end-to-end golden requests.

use serde_json::json;
use tokenizers::Tokenizer;

use crate::json::J;
use crate::util::{HarnessError, Result, read_reference_text};
use crate::{Context, ensure, obj};

const PARSE_PATH: &str = "schema/prompt_parse.json";
const TOKENIZE_PATH: &str = "schema/prompt_tokenize.json";
const SHAPES_PATH: &str = "schema/response_shapes.json";
const E2E_PATH: &str = "schema/e2e_llama3_requests.json";

const SCHEMA_RS: &str = "infire-server/src/schema.rs";
const SSE_RS: &str = "infire-server/src/sse.rs";
const TESTDATA_TEMPLATE: &str = "infire-server/testdata/chat_template_llama3.jinja";

type Case = (String, String, &'static str);

pub fn generate(ctx: &mut Context) -> Result<()> {
    generate_parse(ctx)?;
    generate_tokenize(ctx)?;
    generate_shapes(ctx)?;
    generate_e2e(ctx)
}

fn tool_json(tool: &infire_server::schema::Tool) -> String {
    serde_json::to_string(tool).unwrap()
}

/// Structured dump of a parsed `Prompt`.
fn dump_prompt(prompt: &infire_server::schema::Prompt) -> J {
    use infire_server::schema::PromptKind;
    let kind = match &prompt.prompt {
        PromptKind::Prompt { prompt, raw, tools } => obj! {
            "kind" => "prompt",
            "prompt" => prompt.as_str(),
            "raw" => *raw,
            "tools" => tools.iter().map(|t| J::str(tool_json(t))).collect::<Vec<J>>(),
        },
        PromptKind::Chat { messages, tools } => obj! {
            "kind" => "chat",
            "messages" => messages
                .iter()
                .map(|m| obj! {
                    "role" => format!("{:?}", m.role).to_lowercase(),
                    "content" => m.content.as_str(),
                })
                .collect::<Vec<J>>(),
            "tools" => tools.iter().map(|t| J::str(tool_json(t))).collect::<Vec<J>>(),
        },
    };
    J::obj(vec![
        ("prompt_kind".into(), kind),
        ("fields".into(), fields(prompt)),
        ("debug".into(), J::str(format!("{prompt:?}"))),
    ])
}

fn fields(prompt: &infire_server::schema::Prompt) -> J {
    obj! {
        "stream" => prompt.stream,
        "max_tokens" => prompt.max_tokens,
        "ignore_eos" => prompt.ignore_eos,
        "temperature" => J::F32(prompt.temperature),
        "top_p" => prompt.top_p.map(J::F32),
        "top_k" => prompt.top_k,
        "seed" => prompt.seed,
        "repetition_penalty" => prompt.repetition_penalty.map(J::F32),
        "frequency_penalty" => prompt.frequency_penalty.map(J::F32),
        "presence_penalty" => prompt.presence_penalty.map(J::F32),
    }
}

fn generate_parse(ctx: &mut Context) -> Result<()> {
    let mut cases: Vec<Case> = Vec::new();

    // Exact request bodies of the reference's schema unit tests.
    let source = read_reference_text(&ctx.reference_dir, SCHEMA_RS)?;
    let bodies = crate::e2e::string_literals_with_test_names(&source, "mod test {")?;
    let mut test_index = 0;
    for (body, test) in bodies {
        if body.starts_with('{')
            && serde_json::from_str::<serde_json::Value>(&body)
                .map(|v| v.is_object())
                .unwrap_or(false)
        {
            test_index += 1;
            cases.push((
                format!("reference_test_body_{test_index}"),
                body,
                Box::leak(
                    format!("JSON body of the unit test {test} in infire/infire-server/src/schema.rs")
                        .into_boxed_str(),
                ),
            ));
        }
    }
    ensure!(test_index == 9, "expected nine JSON bodies in schema.rs tests, found {test_index}");

    let built: Vec<(&str, serde_json::Value, &str)> = vec![
        ("defaults_with_prompt", json!({"prompt": "hi"}), "Every optional field takes its default"),
        ("raw_prompt", json!({"prompt": "hi", "raw": true}), "raw: true"),
        ("all_fields", json!({
            "prompt": "Write a haiku", "raw": false, "stream": true, "max_tokens": 7,
            "ignore_eos": true, "temperature": 0.0, "top_p": 0.9, "top_k": 40, "seed": 123,
            "repetition_penalty": 1.1, "frequency_penalty": 0.5, "presence_penalty": 0.25,
            "tools": [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        }), "Every field set explicitly"),
        ("prompt_with_tools", json!({"prompt": "hi", "tools": [
            {"name": "getWeather", "description": "Return the weather", "parameters": {"type": "object", "required": ["latitude"], "properties": {"latitude": {"type": "string"}}}}
        ]}), "tools make a non-raw prompt go through the chat template"),
        ("chat_minimal", json!({"messages": [{"role": "user", "content": "hello"}]}), "messages choose the chat variant"),
        ("chat_empty_messages", json!({"messages": []}), "An empty message list parses"),
        ("chat_all_roles", json!({"messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}, {"role": "ipython", "content": "i"},
            {"role": "tool", "content": "t"}
        ]}), "Every role"),
        ("chat_with_tools", json!({"messages": [{"role": "user", "content": "weather?"}], "tools": [
            {"name": "getTime", "description": "time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}
        ]}), "tools without required"),
        ("prompt_and_messages", json!({"prompt": "p", "messages": [{"role": "user", "content": "m"}]}), "The untagged enum tries the prompt variant first"),
        ("prompt_not_a_string_with_messages", json!({"prompt": 5, "messages": [{"role": "user", "content": "m"}]}), "The prompt variant fails, so the chat variant is used"),
        ("temperature_integer", json!({"prompt": "hi", "temperature": 1}), "Integer for an f32 field"),
        ("temperature_exponent", json!({"prompt": "hi", "temperature": 1e-1}), "Exponent notation"),
        ("temperature_negative", json!({"prompt": "hi", "temperature": -0.5}), "Negative temperature parses"),
        ("temperature_above_one", json!({"prompt": "hi", "temperature": 2.5}), "Above one parses"),
        ("max_tokens_zero", json!({"prompt": "hi", "max_tokens": 0}), "Zero parses; it is rejected later by tokenize"),
        ("unknown_field_ignored", json!({"prompt": "hi", "n": 1, "stop": ["\n"]}), "Unknown fields are ignored"),
        ("optional_null", json!({"prompt": "hi", "top_p": null, "top_k": null, "seed": null, "repetition_penalty": null}), "null is None"),
        ("tools_empty_with_prompt", json!({"prompt": "hi", "tools": []}), "Empty tools list"),
        ("tool_properties_null", json!({"prompt": "hi", "tools": [
            {"name": "f", "description": "d", "parameters": {"type": "object", "required": null, "properties": null}}
        ]}), "required null, properties null"),
        ("tool_properties_scalar", json!({"prompt": "hi", "tools": [
            {"name": "f", "description": "d", "parameters": {"type": "object", "properties": 5}}
        ]}), "properties is free-form JSON"),
        ("tool_extra_field_ignored", json!({"prompt": "hi", "tools": [
            {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}, "strict": true}
        ]}), "Unknown tool field"),
        ("max_tokens_u64_max", json!({"prompt": "hi", "max_tokens": 18446744073709551615u64}), "usize::MAX"),
        ("seed_u64_max", json!({"prompt": "hi", "seed": 18446744073709551615u64}), "u64::MAX"),
        ("top_k_u32_max", json!({"prompt": "hi", "top_k": 4294967295u32}), "u32::MAX"),
        ("escaped_string", json!({"prompt": "line1\nline2\t\"quoted\" \\ back /slash \u{00e9} \u{1f600}"}), "JSON escapes and non-ASCII"),
    ];
    for (name, value, note) in &built {
        cases.push((name.to_string(), serde_json::to_string_pretty(value).unwrap(), note));
    }
    cases.push((
        "unicode_escapes_in_body".to_string(),
        r#"{"prompt": "é😀"}"#.replace('é', "\\u00e9").replace('😀', "\\ud83d\\ude00"),
        "Non-ASCII written as \\u escapes, including a surrogate pair",
    ));

    let invalid: Vec<(&str, String, &str)> = vec![
        ("empty_object", "{}".into(), "prompt or messages missing"),
        ("missing_prompt_kind", json!({"stream": true}).to_string(), ""),
        ("empty_body", "".into(), ""),
        ("whitespace_body", "  \n ".into(), ""),
        ("null_body", "null".into(), ""),
        ("array_body", "[]".into(), ""),
        ("string_body", "\"prompt\"".into(), ""),
        ("prompt_not_a_string", json!({"prompt": 5}).to_string(), ""),
        ("prompt_null", json!({"prompt": null}).to_string(), ""),
        ("raw_not_a_bool", json!({"prompt": "hi", "raw": 1}).to_string(), ""),
        ("raw_string", json!({"prompt": "hi", "raw": "true"}).to_string(), ""),
        ("tools_not_a_list", json!({"prompt": "hi", "tools": "x"}).to_string(), ""),
        ("tool_missing_description", json!({"prompt": "hi", "tools": [{"name": "f", "parameters": {"type": "object"}}]}).to_string(), ""),
        ("tool_missing_parameters_type", json!({"prompt": "hi", "tools": [{"name": "f", "description": "d", "parameters": {}}]}).to_string(), ""),
        ("tool_required_not_a_list", json!({"prompt": "hi", "tools": [{"name": "f", "description": "d", "parameters": {"type": "object", "required": "a"}}]}).to_string(), ""),
        ("messages_not_a_list", json!({"messages": "x"}).to_string(), ""),
        ("message_missing_content", json!({"messages": [{"role": "user"}]}).to_string(), ""),
        ("message_unknown_role", json!({"messages": [{"role": "developer", "content": "x"}]}).to_string(), ""),
        ("message_uppercase_role", json!({"messages": [{"role": "User", "content": "x"}]}).to_string(), ""),
        ("message_content_not_a_string", json!({"messages": [{"role": "user", "content": 5}]}).to_string(), ""),
        ("duplicate_field", r#"{"prompt": "a", "prompt": "b"}"#.into(), ""),
        ("max_tokens_negative", json!({"prompt": "hi", "max_tokens": -1}).to_string(), ""),
        ("max_tokens_float", json!({"prompt": "hi", "max_tokens": 1.5}).to_string(), ""),
        ("max_tokens_whole_float", r#"{"prompt": "hi", "max_tokens": 1.0}"#.into(), ""),
        ("max_tokens_exponent", r#"{"prompt": "hi", "max_tokens": 1e2}"#.into(), ""),
        ("max_tokens_string", json!({"prompt": "hi", "max_tokens": "5"}).to_string(), ""),
        ("max_tokens_null", json!({"prompt": "hi", "max_tokens": null}).to_string(), ""),
        ("max_tokens_above_usize", r#"{"prompt": "hi", "max_tokens": 18446744073709551616}"#.into(), ""),
        ("temperature_string", json!({"prompt": "hi", "temperature": "0.5"}).to_string(), ""),
        ("stream_string", json!({"prompt": "hi", "stream": "yes"}).to_string(), ""),
        ("ignore_eos_number", json!({"prompt": "hi", "ignore_eos": 1}).to_string(), ""),
        ("top_k_negative", json!({"prompt": "hi", "top_k": -1}).to_string(), ""),
        ("top_k_above_u32", r#"{"prompt": "hi", "top_k": 4294967296}"#.into(), ""),
        ("top_k_float", r#"{"prompt": "hi", "top_k": 1.0}"#.into(), ""),
        ("seed_above_u64", r#"{"prompt": "hi", "seed": 18446744073709551616}"#.into(), ""),
        ("seed_negative", json!({"prompt": "hi", "seed": -1}).to_string(), ""),
        ("top_p_string", json!({"prompt": "hi", "top_p": "0.9"}).to_string(), ""),
        ("top_p_bool", json!({"prompt": "hi", "top_p": true}).to_string(), ""),
        ("trailing_comma", r#"{"prompt": "hi",}"#.into(), ""),
        ("leading_comma", r#"{"prompt": "hi",, "stream": true}"#.into(), ""),
        ("single_quotes", r#"{'prompt': 'hi'}"#.into(), ""),
        ("unquoted_key", r#"{prompt: "hi"}"#.into(), ""),
        ("comment", r#"{"prompt": "hi" /* c */}"#.into(), ""),
        ("trailing_garbage", r#"{"prompt": "hi"} x"#.into(), ""),
        ("unclosed", r#"{"prompt": "hi""#.into(), ""),
        ("nan", r#"{"prompt": "hi", "temperature": NaN}"#.into(), ""),
        ("byte_order_mark", "\u{feff}{\"prompt\": \"hi\"}".into(), ""),
        ("raw_control_char_in_string", "{\"prompt\": \"a\tb\"}".into(), "A literal tab is not allowed in a JSON string"),
        ("escaped_control_chars", "{\"prompt\": \"a\\u0000b\\u001f\"}".into(), "Escaped control characters are allowed"),
    ];
    cases.extend(invalid.into_iter().map(|(n, b, note)| (n.to_string(), b, note)));

    let mut records = Vec::new();
    let mut parsed = 0;
    for (name, body, note) in &cases {
        let base = vec![
            ("name".to_string(), J::str(name)),
            ("note".to_string(), J::str(*note)),
            ("body".to_string(), J::str(body)),
        ];
        let record = match serde_json::from_str::<infire_server::schema::Prompt>(body) {
            Ok(prompt) => {
                parsed += 1;
                J::Obj(
                    base.into_iter()
                        .chain([
                            ("ok".to_string(), true.into()),
                            ("prompt".to_string(), dump_prompt(&prompt)),
                        ])
                        .collect(),
                )
            }
            Err(err) => J::Obj(
                base.into_iter()
                    .chain([
                        ("ok".to_string(), false.into()),
                        (
                            "error".to_string(),
                            obj! {
                                "category" => format!("{:?}", err.classify()),
                                "line" => err.line(),
                                "column" => err.column(),
                                "message" => err.to_string(),
                            },
                        ),
                    ])
                    .collect(),
            ),
        };
        records.push(record);
    }
    let count = records.len();
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.schema.prompt_parse/1")),
        (
            "source".into(),
            J::str("infire/infire-server/src/schema.rs (Prompt, PromptKind)"),
        ),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "cases" => "serde_json::from_str::<Prompt>(body). `body` is the exact text. The default feature set is used (no disagg-pd): request_id, prefill_host and prefill_port are then unknown fields and are ignored.",
                "prompt_kind" => "PromptKind is untagged: a body with a string `prompt` is the prompt variant (messages are ignored); otherwise the chat variant is tried.",
                "defaults" => "stream false, max_tokens 256, ignore_eos false, temperature 0.6, top_p / top_k / seed / penalties None, raw false, tools empty.",
                "tools" => "Tool serialized by serde in struct order: name, description, parameters {type, required (omitted when None), properties}. properties is free-form JSON; without the preserve_order feature serde_json keeps object keys sorted.",
                "error" => "serde_json::Error: category (Syntax, Data, Eof or Io), 1-based line and column of the failure, and the message (documentation only). The C++ port must accept and reject the same bodies.",
            },
        ),
        ("cases".into(), J::Arr(records)),
    ]);
    ctx.fixtures.add(PARSE_PATH, &fixture)?;
    ctx.fixtures.note(PARSE_PATH, "cases", count);
    ctx.fixtures.note(PARSE_PATH, "parsed", parsed);
    Ok(())
}

/// `kind` of a failed tokenize outcome.
fn outcome_kind(record: &J) -> Option<String> {
    let J::Obj(pairs) = record else {
        return None;
    };
    let outcome = &pairs.iter().find(|(k, _)| k == "outcome")?.1;
    let J::Obj(fields) = outcome else {
        return None;
    };
    fields
        .iter()
        .find(|(k, _)| k == "kind")
        .and_then(|(_, v)| match v {
            J::Str(kind) => Some(kind.clone()),
            _ => None,
        })
}

fn outcome_message(record: &J) -> Option<String> {
    let J::Obj(pairs) = record else {
        return None;
    };
    let outcome = &pairs.iter().find(|(k, _)| k == "outcome")?.1;
    let J::Obj(fields) = outcome else {
        return None;
    };
    fields
        .iter()
        .find(|(k, _)| k == "message")
        .and_then(|(_, v)| match v {
            J::Str(message) => Some(message.clone()),
            _ => None,
        })
}

fn generate_tokenize(ctx: &mut Context) -> Result<()> {
    use infire_model_bundle::ModelType;
    use infire_server::schema::{ChatTemplate, Prompt, PromptTokenizeError};

    let testdata = read_reference_text(&ctx.reference_dir, TESTDATA_TEMPLATE)?;
    let byte = crate::chat::byte_identity_tokenizer()?;
    let wordlevel = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
    let mut tokenizers: Vec<(String, &Tokenizer)> = vec![
        ("byte-identity".to_string(), &byte),
        ("wordlevel-default".to_string(), &wordlevel),
    ];
    for spec in crate::tokenizer::tokenizer_specs(ctx) {
        // The mock tokenizer lives long enough: it is leaked here, which is
        // fine for a short-lived generator process.
        let mut raw = Tokenizer::from_file(&spec.path)
            .map_err(|err| HarnessError(format!("{}: {err}", spec.name)))?;
        raw.set_encode_special_tokens(false);
        tokenizers.push((spec.name.clone(), Box::leak(Box::new(raw))));
    }

    let templates: Vec<(&str, String)> = vec![
        ("bos_only", "{{ bos_token }}".to_string()),
        ("messages_json", "{{ messages | tojson }}".to_string()),
        (
            "tools_or_bos",
            "{% if custom_tools is not none %}TOOLS:{{ custom_tools | tojson }}{% else %}{{ bos_token }}{% endif %}".to_string(),
        ),
        ("missing_function", "{{ missing_function() }}".to_string()),
        ("testdata_llama3", testdata.clone()),
    ];

    let tools = json!([{
        "name": "getWeather",
        "description": "Return the weather for a latitude and longitude",
        "parameters": {"type": "object", "properties": {"latitude": {"type": "string"}, "longitude": {"type": "string"}}, "required": ["latitude", "longitude"]}
    }]);
    let bodies: Vec<(&str, serde_json::Value, Option<usize>, &str)> = vec![
        ("raw_prompt", json!({"prompt": "hello", "raw": true}), None, "encode_fast(prompt, false)"),
        ("prompt_with_bos", json!({"prompt": "hello"}), None, "non-raw without tools: encode_fast(bos + prompt)"),
        ("prompt_empty_raw", json!({"prompt": "", "raw": true}), None, "EmptyPrompt is returned before the tokenizer runs"),
        ("prompt_empty_non_raw", json!({"prompt": ""}), None, "bos + empty prompt is not empty"),
        ("raw_with_tools", json!({"prompt": "hello", "raw": true, "tools": tools}), None, "raw ignores tools"),
        ("prompt_with_tools", json!({"prompt": "weather in Paris?", "tools": tools}), None, "non-raw with tools: one user message through the template"),
        ("chat", json!({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]}), None, ""),
        ("chat_with_tools", json!({"messages": [{"role": "user", "content": "weather?"}], "tools": tools}), None, ""),
        ("chat_empty_messages", json!({"messages": []}), None, "Depends on the template"),
        ("chat_unicode", json!({"messages": [{"role": "user", "content": "你好 🌍 café"}]}), None, ""),
        ("max_tokens_zero_raw", json!({"prompt": "hello", "raw": true, "max_tokens": 0}), None, "MaxTokensZero"),
        ("max_tokens_zero_non_raw", json!({"prompt": "hello", "max_tokens": 0}), None, ""),
        ("max_tokens_zero_empty_raw", json!({"prompt": "", "raw": true, "max_tokens": 0}), None, "max_tokens is checked before the empty prompt"),
        ("max_tokens_zero_stream", json!({"prompt": "hello", "raw": true, "max_tokens": 0, "stream": true}), None, "stream does not change the order"),
        ("context_exact", json!({"prompt": "hello", "raw": true}), Some(5), "prompt_len == max_context_window is exceeded"),
        ("context_one_less", json!({"prompt": "hello", "raw": true}), Some(4), ""),
        ("context_one_more", json!({"prompt": "hello", "raw": true}), Some(6), ""),
        ("context_zero", json!({"prompt": "hello", "raw": true}), Some(0), ""),
        ("context_one", json!({"prompt": "hello", "raw": true}), Some(1), ""),
        ("context_raw_empty", json!({"prompt": "", "raw": true}), Some(0), "EmptyPrompt wins over the context check"),
        ("prompt_long_raw", json!({"prompt": "x".repeat(300)}), None, ""),
    ];

    let mut records = Vec::new();
    for (tokenizer_name, tokenizer) in &tokenizers {
        for (template_name, template) in &templates {
            let chat_template =
                ChatTemplate::new(template.clone(), "<s>".to_string(), ModelType::Llama)
                    .map_err(|err| HarnessError(format!("{template_name}: {err}")))?;
            for (name, body, max_context_window, note) in &bodies {
                let body_text = serde_json::to_string(body).unwrap();
                let prompt: Prompt = serde_json::from_str(&body_text)
                    .map_err(|err| HarnessError(format!("{name}: {err}")))?;
                let outcome = match prompt.tokenize(&chat_template, tokenizer, *max_context_window) {
                    Ok(ids) => {
                        let text = tokenizer.decode(&ids, false).unwrap_or_default();
                        obj! {"ok" => true, "ids" => ids, "text" => text}
                    }
                    Err(err @ PromptTokenizeError::EmptyPrompt) => error(&err, "EmptyPrompt", J::Null),
                    Err(err @ PromptTokenizeError::MaxTokensZero) => error(&err, "MaxTokensZero", J::Null),
                    Err(err @ PromptTokenizeError::ExceededContextWindow(len)) => {
                        error(&err, "ExceededContextWindow", len.into())
                    }
                    Err(err @ PromptTokenizeError::Processing(_)) => {
                        let PromptTokenizeError::Processing(message) = &err else {
                            unreachable!()
                        };
                        error(&err, "Processing", J::str(message.clone()))
                    }
                };
                records.push(obj! {
                    "tokenizer" => tokenizer_name.as_str(),
                    "template" => *template_name,
                    "name" => *name,
                    "note" => *note,
                    "body" => body_text,
                    "max_context_window" => *max_context_window,
                    "outcome" => outcome,
                });
            }
        }
    }
    let count = records.len();

    // Ported expectations of the reference unit tests (schema.rs::test).
    let record = |tokenizer: &str, template: &str, name: &str| -> J {
        records
            .iter()
            .find(|r| {
                matches!(r, J::Obj(pairs)
                    if pairs.contains(&("tokenizer".to_string(), J::str(tokenizer)))
                        && pairs.contains(&("template".to_string(), J::str(template)))
                        && pairs.contains(&("name".to_string(), J::str(name))))
            })
            .unwrap_or_else(|| panic!("record {tokenizer}/{template}/{name}"))
            .clone()
    };
    let kind_is = |tokenizer: &str, template: &str, name: &str, kind: &str| {
        outcome_kind(&record(tokenizer, template, name)).as_deref() == Some(kind)
    };
    // request_edges_reject_raw_empty_and_zero_max_tokens_before_tokenization
    ensure!(kind_is("wordlevel-default", "bos_only", "prompt_empty_raw", "EmptyPrompt"), "raw empty");
    ensure!(kind_is("wordlevel-default", "bos_only", "max_tokens_zero_raw", "MaxTokensZero"), "max_tokens 0");
    ensure!(kind_is("wordlevel-default", "bos_only", "max_tokens_zero_stream", "MaxTokensZero"), "max_tokens 0 with stream");
    // tokenizer_failure_returns_prompt_error
    ensure!(kind_is("wordlevel-default", "bos_only", "prompt_with_bos", "Processing"), "tokenizer failure, non-raw");
    ensure!(kind_is("wordlevel-default", "bos_only", "prompt_with_tools", "Processing"), "tokenizer failure, tools");
    // invalid_chat_template_render_returns_prompt_error
    ensure!(
        outcome_message(&record("wordlevel-default", "missing_function", "chat"))
            .is_some_and(|m| m.contains("missing_function")),
        "template render error"
    );

    let fixture = J::obj(vec![
        (
            "schema".into(),
            J::str("infire.golden.schema.prompt_tokenize/1"),
        ),
        (
            "source".into(),
            J::str("infire/infire-server/src/schema.rs::Prompt::tokenize"),
        ),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "cases" => "Prompt::tokenize(&ChatTemplate::new(template, \"<s>\", Llama), tokenizer, max_context_window) for every tokenizer, template and body.",
                "byte-identity" => "The harness's in-memory tokenizer with one token per byte: ids are the GPT-2 byte-level alphabet indices (not byte values) and `text` is decode(ids), the exact prompt string the reference would submit.",
                "wordlevel-default" => "Tokenizer::new(WordLevel::default()), the tokenizer the reference's unit tests use; every encode of real text fails.",
                "order" => "max_tokens == 0 is checked first, then the raw-empty prompt, then tokenisation, then an empty result, then the context window (prompt_len >= max_context_window).",
                "outcome" => "ok with ids and text, or the PromptTokenizeError kind, `message` for Processing and `client_message`, the text the service sends with status 400 (null when the service answers 500 instead).",
                "ported_tests" => "The harness re-asserted the expectations of the reference unit tests request_edges_reject_raw_empty_and_zero_max_tokens_before_tokenization, invalid_chat_template_render_returns_prompt_error and tokenizer_failure_returns_prompt_error on these records.",
            },
        ),
        (
            "templates".into(),
            J::Arr(
                templates
                    .iter()
                    .map(|(n, t)| obj! {"name" => *n, "source" => t.as_str()})
                    .collect(),
            ),
        ),
        ("cases".into(), J::Arr(records)),
    ]);
    ctx.fixtures.add(TOKENIZE_PATH, &fixture)?;
    ctx.fixtures.note(TOKENIZE_PATH, "cases", count);
    Ok(())
}

fn error(err: &infire_server::schema::PromptTokenizeError, kind: &str, detail: J) -> J {
    let mut pairs = vec![
        ("ok".to_string(), false.into()),
        ("kind".to_string(), kind.into()),
        (
            "client_message".to_string(),
            J::opt_str(err.client_message().map(String::from)),
        ),
    ];
    match detail {
        J::Null => {}
        J::Str(message) => pairs.push(("message".to_string(), J::Str(message))),
        other => pairs.push(("prompt_len".to_string(), other)),
    }
    J::Obj(pairs)
}

fn generate_shapes(ctx: &mut Context) -> Result<()> {
    use infire_server::schema::{PromptResponse, Usage};
    use infire_server::sse;

    let sse_source = read_reference_text(&ctx.reference_dir, SSE_RS)?;
    let charset_start = sse_source
        .find("const PADDING_CHARSET")
        .and_then(|at| sse_source[at..].find('"').map(|q| at + q))
        .ok_or_else(|| HarnessError(format!("{SSE_RS}: PADDING_CHARSET missing")))?;
    let charset = crate::e2e::string_literal(&sse_source, charset_start)
        .ok_or_else(|| HarnessError(format!("{SSE_RS}: PADDING_CHARSET unparsable")))?
        .0;
    ensure!(charset.len() == 50, "PADDING_CHARSET has 50 characters");

    let tool_call =
        |text: &str| -> infire_server::schema::ToolCall { serde_json::from_str(text).unwrap() };
    let responses = vec![
        (
            "plain",
            PromptResponse {
                response: "Hello, world!\n".to_string(),
                usage: Usage {
                    prompt_tokens: 12,
                    completion_tokens: 7,
                    total_tokens: 19,
                },
                tool_calls: vec![],
            },
        ),
        (
            "with_tool_calls",
            PromptResponse {
                response: String::new(),
                usage: Usage::default(),
                tool_calls: vec![
                    tool_call(r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#),
                    tool_call(r#"{"name": "get_time", "parameters": null}"#),
                ],
            },
        ),
        (
            "unicode_and_escapes",
            PromptResponse {
                response: "café 😀 \"quoted\" \\ back\ttab".to_string(),
                usage: Usage::default(),
                tool_calls: vec![],
            },
        ),
    ];
    let mut frames = Vec::new();
    let mut lengths = std::collections::BTreeMap::new();
    for (name, response) in &responses {
        let json = serde_json::to_string(response).unwrap();
        // The padding is random, so only its range and alphabet are recorded.
        // It is the last member of the frame's JSON object; cutting it off
        // keeps the member order of the real frame.
        let mut without_padding = J::Null;
        for _ in 0..20_000 {
            let event = sse::event(response).unwrap();
            let body = event
                .strip_prefix("data: ")
                .and_then(|rest| rest.strip_suffix("\n\n"))
                .unwrap_or_else(|| panic!("unexpected frame {event:?}"));
            let at = body
                .rfind(",\"p\":\"")
                .unwrap_or_else(|| panic!("frame without padding member: {body}"));
            let padding_end = at + ",\"p\":\"".len() + body[at + ",\"p\":\"".len()..]
                .find('"')
                .unwrap();
            let padding = body[at + ",\"p\":\"".len()..padding_end].to_string();
            let stripped = format!("{}{}", &body[..at], &body[padding_end + 1..]);
            ensure!(
                serde_json::from_str::<serde_json::Value>(&stripped).unwrap()
                    == serde_json::from_str::<serde_json::Value>(&json).unwrap(),
                "frame without padding differs from the response JSON"
            );
            ensure!(
                padding.len() < charset.len() && padding.chars().all(|c| charset.contains(c)),
                "padding {padding:?} outside the documented range"
            );
            *lengths.entry(padding.len()).or_insert(0usize) += 1;
            without_padding = J::str(format!("data: {stripped}\n\n"));
        }
        // With 20_000 draws every length in 0..50 shows up with overwhelming
        // probability; a missing one would mean the documented range is wrong.
        let observed: Vec<usize> = lengths.keys().copied().collect();
        ensure!(
            observed == (0..charset.len()).collect::<Vec<usize>>(),
            "padding lengths observed: {observed:?}"
        );
        let J::Str(frame) = without_padding else {
            unreachable!()
        };
        frames.push(obj! {
            "name" => *name,
            "json" => json,
            "frame_without_padding" => frame,
        });
    }

    let shapes = J::obj(vec![
        (
            "schema".into(),
            J::str("infire.golden.schema.response_shapes/1"),
        ),
        (
            "source".into(),
            J::str("infire/infire-server/src/schema.rs (PromptResponse, Usage, ToolCall), infire/infire-server/src/sse.rs"),
        ),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "frames" => "sse::event(&PromptResponse) returns `data: {json}\\n\\n` where json is the response with a `p` member appended: a random prefix of padding_charset, 0 to 49 characters long. `json` is the response alone; `frame_without_padding` is the real frame with the `p` member cut off, so it keeps the member order of the wire format (response, usage, tool_calls). The padding is not reproducible and its length distribution was verified to cover 0..=49.",
                "non_streaming_body" => "On every path a non-streaming request returns `json` followed by a newline with content type application/json.",
                "tool_calls" => "tool_calls is omitted when empty. Each ToolCall serializes as {\"name\": …, \"parameters\": …}.",
                "content_types" => "Documented from service.rs (private, not exercised here): text/plain for raw responses, text/event-stream for the three SSE formats, application/json for non-streaming bodies.",
            },
        ),
        ("padding_charset".into(), charset.as_str().into()),
        ("padding_length_range".into(), vec![0, charset.len() - 1].into()),
        ("frames".into(), J::Arr(frames)),
        ("done_frame".into(), sse::done().into()),
        ("raw_frame".into(), sse::event_raw("{\"a\": 1}").into()),
        (
            "usage".into(),
            serde_json::to_string(&Usage {
                prompt_tokens: 3,
                completion_tokens: 4,
                total_tokens: 7,
            })
            .unwrap()
            .into(),
        ),
    ]);
    ctx.fixtures.add(SHAPES_PATH, &shapes)?;
    ctx.fixtures.note(SHAPES_PATH, "frames", responses.len());
    Ok(())
}

fn generate_e2e(ctx: &mut Context) -> Result<()> {
    let requests = crate::e2e::golden_requests(&ctx.reference_dir)?;
    let mut records = Vec::new();
    for request in &requests {
        let parsed = match serde_json::from_str::<infire_server::schema::Prompt>(&request.request_json)
        {
            Ok(prompt) => obj! {"ok" => true, "prompt" => dump_prompt(&prompt)},
            Err(err) => obj! {"ok" => false, "error" => err.to_string()},
        };
        records.push(obj! {
            "name" => request.name.as_str(),
            "test" => request.test,
            "body" => request.request_json.as_str(),
            "expected_response" => request.expected_response.as_deref(),
            "expect_difference" => request.expect_difference,
            "expected_contains" => request.expected_contains.iter().map(|s| s.as_str()).collect::<Vec<&str>>(),
            "parsed" => parsed,
        });
    }
    let count = records.len();
    let fixture = J::obj(vec![
        (
            "schema".into(),
            J::str("infire.golden.schema.e2e_requests/1"),
        ),
        (
            "source".into(),
            J::str("infire/infire-server/src/main.rs (tests e2e_llama3_basic, e2e_llama3_penalties, e2e_llama3_needle_in_haystack)"),
        ),
        (
            "provenance".into(),
            J::str("public_api + static extraction"),
        ),
        (
            "semantics".into(),
            obj! {
                "body" => "The exact HTTP request body the reference end-to-end test sends, rebuilt from the literals of main.rs. The needle requests bury the needle in the haystack exactly as bury_needle does: the lines before and after it are concatenated without separators.",
                "expected_response" => "The text the reference test asserts (null when it only asserts substrings). expect_difference true means the test asserts the response differs from expected_response.",
                "parsed" => "Prompt parsed from body by the reference.",
                "use" => "These requests need a GPU and the Llama-3.1-8B-Instruct checkpoint (roadmap M00-T03); they are recorded here so the C++ e2e tests send and expect the same strings.",
            },
        ),
        ("cases".into(), J::Arr(records)),
    ]);
    ctx.fixtures.add(E2E_PATH, &fixture)?;
    ctx.fixtures.note(E2E_PATH, "requests", count);
    Ok(())
}
