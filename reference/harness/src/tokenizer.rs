//! Tokenizer fixtures for every tokenizer available to the harness.
//!
//! The reference encodes prompts with `Tokenizer::encode_fast(text, false)` on
//! a tokenizer whose added special tokens are not encoded (`raw_tokenizer`), and
//! decodes streamed tokens with `tokenizers::step_decode_stream(tokenizer,
//! token, true, …)` on the bundle tokenizer. Both routes are recorded for the
//! two mock-bundle tokenizers of the reference and for every tokenizer passed
//! with `--tokenizer NAME=PATH`.

use std::path::PathBuf;

use rand::{Rng, SeedableRng};
use tokenizers::{Tokenizer, step_decode_stream};

use crate::corpus::{STREAM_CATEGORIES, Text, corpus};
use crate::json::J;
use crate::util::{HarnessError, Result, sha256_hex};
use crate::{Context, ensure, obj};

const CORPUS_PATH: &str = "tokenizer/corpus.json";
const MOCK_LLAMA3: &str = "infire-model-bundle/tests/llama3-mock-bundle/tokenizer.json";
const MOCK_LLAMA4: &str = "infire-model-bundle/tests/llama4-mock-bundle/tokenizer.json";

/// Token strings are recorded for encodings up to this length.
const MAX_TOKEN_STRINGS: usize = 256;
/// Single-id decodes are recorded for ids below this bound, plus a seeded sample.
const MAX_SINGLE_IDS: usize = 8192;
/// Random id sequences per tokenizer.
const RANDOM_SEQUENCES: usize = 24;
const RANDOM_SEQUENCE_LEN: usize = 48;

pub struct TokenizerSpec {
    pub name: String,
    pub path: PathBuf,
    /// Path relative to the repository, or the file name for external files.
    pub display_path: String,
    pub origin: &'static str,
}

pub fn tokenizer_specs(ctx: &Context) -> Vec<TokenizerSpec> {
    let reference = &ctx.reference_dir;
    let mut specs = vec![
        TokenizerSpec {
            name: "llama3-mock".to_string(),
            path: reference.join(MOCK_LLAMA3),
            display_path: format!("infire/{MOCK_LLAMA3}"),
            origin: "reference mock bundle",
        },
        TokenizerSpec {
            name: "llama4-mock".to_string(),
            path: reference.join(MOCK_LLAMA4),
            display_path: format!("infire/{MOCK_LLAMA4}"),
            origin: "reference mock bundle",
        },
    ];
    for (name, path) in &ctx.extra_tokenizers {
        specs.push(TokenizerSpec {
            name: name.clone(),
            path: path.clone(),
            display_path: path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            origin: "external tokenizer.json passed with --tokenizer",
        });
    }
    specs
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    let texts = corpus(&ctx.reference_dir)?;
    let count = texts.len();
    let corpus_fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.tokenizer.corpus/1")),
        (
            "semantics".into(),
            obj! {
                "texts" => "Every string the tokenizer, chat and schema fixtures are evaluated on. `text` is the exact string (JSON escaping only); `utf8_bytes` and `chars` are its lengths.",
                "categories" => "reference: read from the reference tree (haystack, chat template, e2e prompts and responses, unit-test strings). unicode_edges, whitespace, numbers, multilingual, code_and_data, special_token_texts, all_bytes and repetition: hand-written edge cases. random_*: valid UTF-8 built from ChaCha20Rng::seed_from_u64 with fixed constants; every byte value appears in all_bytes.",
            },
        ),
        (
            "texts".into(),
            J::Arr(
                texts
                    .iter()
                    .map(|text| {
                        obj! {
                            "id" => text.id.as_str(),
                            "category" => text.category,
                            "utf8_bytes" => text.text.len(),
                            "chars" => text.text.chars().count(),
                            "text" => text.text.as_str(),
                        }
                    })
                    .collect(),
            ),
        ),
    ]);
    ctx.fixtures.add(CORPUS_PATH, &corpus_fixture)?;
    ctx.fixtures.note(CORPUS_PATH, "texts", count);

    let specs = tokenizer_specs(ctx);
    // Tokenizer files with the same content give the same fixtures: only the
    // first of a group is evaluated; the others get a meta record naming it.
    // The two reference mock bundles ship byte-different but equal files.
    let mut evaluated: Vec<(serde_json::Value, String)> = Vec::new();
    for spec in &specs {
        let bytes = std::fs::read(&spec.path)?;
        let file: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|err| HarnessError(format!("{} is not JSON: {err}", spec.display_path)))?;
        let twin = evaluated
            .iter()
            .find(|(seen, _)| *seen == file)
            .map(|(_, name)| name.clone());
        if twin.is_none() {
            evaluated.push((file, spec.name.clone()));
        }
        generate_tokenizer(ctx, spec, &texts, twin.as_deref())?;
    }
    if !ctx
        .extra_tokenizers
        .iter()
        .any(|(name, _)| name.to_lowercase().contains("kimi"))
    {
        ctx.fixtures.pending(obj! {
            "item" => "tokenizer fixtures for the Kimi K2 tokenizer",
            "reason" => "The repository has no Kimi K2 tokenizer.json (12-token mock vocabularies only) and no checkpoint is available on the development machine (roadmap Q-04, Q-05).",
            "resolution" => "Pass --tokenizer kimi_k2=<path to tokenizer.json> and regenerate.",
        });
    }
    if ctx.extra_tokenizers.is_empty() {
        ctx.fixtures.pending(obj! {
            "item" => "tokenizer fixtures for the real Llama 3.1 and Llama 4 tokenizers",
            "reason" => "Only the 12-token mock tokenizers of the reference are available; they cannot exercise BPE merges, added tokens or multi-byte splits (roadmap Q-05).",
            "resolution" => "Pass --tokenizer llama3_1_8b=<path> --tokenizer llama4_scout=<path> and regenerate.",
        });
    }
    Ok(())
}

fn generate_tokenizer(
    ctx: &mut Context,
    spec: &TokenizerSpec,
    texts: &[Text],
    twin: Option<&str>,
) -> Result<()> {
    let bytes = std::fs::read(&spec.path)?;
    let digest = sha256_hex(&bytes);
    let file: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| HarnessError(format!("{} is not JSON: {err}", spec.display_path)))?;

    let mut bundle = Tokenizer::from_file(&spec.path)
        .map_err(|err| HarnessError(format!("{}: {err}", spec.display_path)))?;
    bundle.set_encode_special_tokens(true);
    let mut raw = Tokenizer::from_file(&spec.path)
        .map_err(|err| HarnessError(format!("{}: {err}", spec.display_path)))?;
    raw.set_encode_special_tokens(false);
    ensure!(
        bundle.get_encode_special_tokens() && !raw.get_encode_special_tokens(),
        "encode_special_tokens flags"
    );

    let dir = format!("tokenizer/{}", spec.name);
    let vocab_size = bundle.get_vocab_size(true);
    let added: Vec<(String, J)> = {
        let mut added: Vec<(u32, tokenizers::AddedToken)> = bundle
            .get_added_tokens_decoder()
            .iter()
            .map(|(id, token)| (*id, token.clone()))
            .collect();
        added.sort_by_key(|(id, _)| *id);
        added
            .into_iter()
            .map(|(id, token)| {
                (
                    id.to_string(),
                    obj! {
                        "content" => token.content,
                        "special" => token.special,
                        "single_word" => token.single_word,
                        "lstrip" => token.lstrip,
                        "rstrip" => token.rstrip,
                        "normalized" => token.normalized,
                    },
                )
            })
            .collect()
    };

    let describe = |value: &serde_json::Value| match value {
        serde_json::Value::Object(map) => {
            let mut out = Vec::new();
            for (key, val) in map {
                // The vocabulary and merges are inputs, not results.
                let val = if key == "vocab" {
                    serde_json::Value::Number(serde_json::Number::from(
                        val.as_object().map_or(0, serde_json::Map::len),
                    ))
                } else if key == "merges" {
                    serde_json::Value::Number(serde_json::Number::from(
                        val.as_array().map_or(0, Vec::len),
                    ))
                } else {
                    val.clone()
                };
                out.push((key.clone(), value_to_j(&val)));
            }
            J::Obj(out)
        }
        other => value_to_j(other),
    };

    let meta = J::obj(vec![
        ("schema".into(), J::str("infire.golden.tokenizer.meta/1")),
        (
            "tokenizer".into(),
            obj! {
                "name" => spec.name.as_str(),
                "origin" => spec.origin,
                "path" => spec.display_path.as_str(),
                "sha256" => digest.as_str(),
                "vocab_size_with_added_tokens" => vocab_size,
                "vocab_size_model_only" => bundle.get_vocab_size(false),
                "identical_content_to" => twin,
                "identical_content_note" => "When set, this tokenizer.json parses to the same JSON as the named tokenizer's, so its fixtures would be the same: read them from that directory.",
            },
        ),
        ("added_tokens".into(), J::Obj(added)),
        ("truncation".into(), describe(&file["truncation"])),
        ("padding".into(), describe(&file["padding"])),
        ("normalizer".into(), describe(&file["normalizer"])),
        ("pre_tokenizer".into(), describe(&file["pre_tokenizer"])),
        ("post_processor".into(), describe(&file["post_processor"])),
        ("decoder".into(), describe(&file["decoder"])),
        ("model".into(), describe(&file["model"])),
    ]);
    ctx.fixtures.add(&format!("{dir}/meta.json"), &meta)?;
    if twin.is_some() {
        return Ok(());
    }


    // id -> token, including added tokens.
    let vocab = bundle.get_vocab(true);
    let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
    let mut by_id: Vec<J> = vec![J::Null; max_id + 1];
    for (token, id) in &vocab {
        by_id[*id as usize] = J::str(token);
    }
    ctx.fixtures.add(
        &format!("{dir}/vocab.json"),
        &J::obj(vec![
            ("schema".into(), J::str("infire.golden.tokenizer.vocab/1")),
            ("vocab_size".into(), vocab_size.into()),
            ("tokens_by_id".into(), J::Arr(by_id)),
        ]),
    )?;

    let encode_path = format!("{dir}/encode.json");
    let mut records = Vec::new();
    let mut ok = 0;
    let mut errors = 0;
    for text in texts {
        let with_special = encode_record(&bundle, &text.text);
        let without_special = encode_record(&raw, &text.text);
        if matches!(&with_special, J::Obj(pairs) if pairs.iter().any(|(k, _)| k == "error")) {
            errors += 1;
        } else {
            ok += 1;
        }
        records.push(obj! {
            "id" => text.id.as_str(),
            "category" => text.category,
            "special_tokens_encoded" => with_special,
            "special_tokens_ignored" => without_special,
        });
    }
    let encode = J::obj(vec![
        ("schema".into(), J::str("infire.golden.tokenizer.encode/1")),
        ("tokenizer".into(), J::str(spec.name.as_str())),
        (
            "semantics".into(),
            obj! {
                "special_tokens_encoded" => "Tokenizer::from_file followed by set_encode_special_tokens(true): the bundle tokenizer the reference decodes with.",
                "special_tokens_ignored" => "The same file with set_encode_special_tokens(false): the raw_tokenizer the reference encodes prompts with (Prompt::tokenize).",
                "ids" => "encode_fast(text, add_special_tokens=false).get_ids(), the only encoding result the reference uses.",
                "tokens" => "id_to_token of every id when the encoding has at most 256 tokens, else null. (encode_fast returns empty token strings, which is why the reference only consumes the ids.)",
                "decode" => "tokenizer.decode(ids, skip_special_tokens) for both settings; `roundtrip` compares the skip_special_tokens=false decoding with the input text.",
                "error" => "tokenizers::Error Display text when the encoding fails; the C++ port must fail on the same texts.",
                "unknown_characters" => "A BPE model without unk_token drops characters that are not in its vocabulary. The mock tokenizers therefore encode only the letters h, e, l, o, w, r and d; most texts round-trip to a shorter string. The fixtures still pin the Llama pre-tokenizer split (contractions, digits, whitespace runs), the decode step and the error cases; BPE merges and added tokens need a real tokenizer.json.",
            },
        ),
        ("results".into(), J::Arr(records)),
    ]);
    ctx.fixtures.add(&encode_path, &encode)?;
    ctx.fixtures.note(&encode_path, "texts", texts.len());
    ctx.fixtures.note(&encode_path, "encoded", ok);
    ctx.fixtures.note(&encode_path, "errors", errors);

    generate_stream(ctx, spec, &dir, &bundle, texts)?;
    Ok(())
}

pub fn value_to_j(value: &serde_json::Value) -> J {
    match value {
        serde_json::Value::Null => J::Null,
        serde_json::Value::Bool(b) => J::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                J::U64(u)
            } else if let Some(i) = n.as_i64() {
                J::I64(i)
            } else {
                J::str(n.to_string())
            }
        }
        serde_json::Value::String(s) => J::str(s),
        serde_json::Value::Array(items) => J::Arr(items.iter().map(value_to_j).collect()),
        // serde_json sorts object keys (no preserve_order feature), so this is
        // the file's content in a stable order.
        serde_json::Value::Object(map) => J::Obj(
            map.iter()
                .map(|(k, v)| (k.clone(), value_to_j(v)))
                .collect(),
        ),
    }
}

fn encode_record(tokenizer: &Tokenizer, text: &str) -> J {
    match tokenizer.encode_fast(text, false) {
        Ok(encoding) => {
            let ids = encoding.get_ids();
            let decode = |skip_special: bool| match tokenizer.decode(ids, skip_special) {
                Ok(text) => obj! {"text" => text},
                Err(err) => obj! {"error" => err.to_string()},
            };
            let decoded_false = tokenizer.decode(ids, false);
            let roundtrip = matches!(&decoded_false, Ok(decoded) if decoded == text);
            obj! {
                "ids" => ids.to_vec(),
                "tokens" => if ids.len() <= MAX_TOKEN_STRINGS {
                    J::Arr(
                        ids.iter()
                            .map(|id| J::opt_str(tokenizer.id_to_token(*id)))
                            .collect(),
                    )
                } else {
                    J::Null
                },
                "decode_skip_special_false" => decode(false),
                "decode_skip_special_true" => decode(true),
                "roundtrip" => roundtrip,
            }
        }
        Err(err) => obj! {"error" => err.to_string()},
    }
}

fn generate_stream(
    ctx: &mut Context,
    spec: &TokenizerSpec,
    dir: &str,
    tokenizer: &Tokenizer,
    texts: &[Text],
) -> Result<()> {
    let mut sequences = Vec::new();
    for text in texts {
        if !STREAM_CATEGORIES.contains(&text.category) {
            continue;
        }
        let Ok(encoding) = tokenizer.encode_fast(text.text.as_str(), false) else {
            continue;
        };
        sequences.push(stream_record(tokenizer, obj! {"source" => "corpus", "text" => text.id.as_str()}, encoding.get_ids()));
    }

    let vocab_size = tokenizer.get_vocab_size(true);
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(0x57EA_0002);
    for index in 0..RANDOM_SEQUENCES {
        let ids: Vec<u32> = (0..RANDOM_SEQUENCE_LEN)
            .map(|_| rng.random_range(0..vocab_size) as u32)
            .collect();
        sequences.push(stream_record(tokenizer, obj! {"source" => "random_ids", "seed" => 0x57EA_0002u64, "index" => index}, &ids));
    }

    let stream = J::obj(vec![
        ("schema".into(), J::str("infire.golden.tokenizer.stream_decode/1")),
        ("tokenizer".into(), J::str(spec.name.as_str())),
        (
            "semantics".into(),
            obj! {
                "source" => "corpus: ids of a corpus text encoded with special tokens ignored (the text id is given); random_ids: a seeded uniform sample of the vocabulary.",
                "steps" => "tokenizers::step_decode_stream(tokenizer, id, skip_special_tokens=true, …) called once per id on a fresh decoder, exactly as service.rs::StepDecoder does: [id, chunk] where chunk is the text emitted by that step or null.",
                "reassembled" => "The chunks joined; `matches_decode` compares it with decode(ids, true), which must hold whenever no step failed.",
            },
        ),
        ("sequences".into(), J::Arr(sequences)),
    ]);
    let path = format!("{dir}/stream_decode.json");
    ctx.fixtures.add(&path, &stream)?;
    ctx.fixtures.note(&path, "sequences", stream.len());

    // Single-id decodes: the decoder output for every (sampled) token.
    let max_id = tokenizer.get_vocab_size(true).min(u32::MAX as usize) as u32;
    let mut ids: Vec<u32> = (0..max_id).filter(|id| (*id as usize) < MAX_SINGLE_IDS).collect();
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(0x57EA_0003);
    if max_id as usize > MAX_SINGLE_IDS {
        for _ in 0..MAX_SINGLE_IDS {
            ids.push(rng.random_range(0..max_id));
        }
        ids.sort();
        ids.dedup();
    }
    let mut single = Vec::new();
    for id in ids {
        single.push(obj! {
            "id" => id,
            "decode_skip_special_false" => decode_one(tokenizer, id, false),
            "decode_skip_special_true" => decode_one(tokenizer, id, true),
        });
    }
    let single_count = single.len();
    let single_fixture = J::obj(vec![
        (
            "schema".into(),
            J::str("infire.golden.tokenizer.single_id_decode/1"),
        ),
        ("tokenizer".into(), J::str(spec.name.as_str())),
        (
            "semantics".into(),
            obj! {
                "ids" => "Every id below 8192, plus a seeded sample when the vocabulary is larger.",
                "decode" => "tokenizer.decode([id], skip_special_tokens) or the error text.",
            },
        ),
        ("results".into(), J::Arr(single)),
    ]);
    let path = format!("{dir}/single_id_decode.json");
    ctx.fixtures.add(&path, &single_fixture)?;
    ctx.fixtures.note(&path, "ids", single_count);
    Ok(())
}

fn decode_one(tokenizer: &Tokenizer, id: u32, skip_special: bool) -> J {
    match tokenizer.decode(&[id], skip_special) {
        Ok(text) => J::str(text),
        Err(err) => obj! {"error" => err.to_string()},
    }
}

fn stream_record(tokenizer: &Tokenizer, source: J, ids: &[u32]) -> J {
    let mut pending: Vec<u32> = Vec::new();
    let mut prefix = String::new();
    let mut prefix_index = 0usize;
    let mut steps = Vec::new();
    let mut emitted = String::new();
    let mut error = J::Null;
    for &id in ids {
        if !error.is_null() {
            steps.push(obj! {"id" => id, "chunk" => J::Null, "skipped" => true});
            continue;
        }
        match step_decode_stream(tokenizer, id, true, &mut pending, &mut prefix, &mut prefix_index) {
            Ok(Some(chunk)) => {
                emitted.push_str(&chunk);
                steps.push(obj! {"id" => id, "chunk" => chunk});
            }
            Ok(None) => steps.push(obj! {"id" => id, "chunk" => J::Null}),
            Err(err) => {
                error = J::str(err.to_string());
                steps.push(obj! {"id" => id, "chunk" => J::Null, "error" => err.to_string()});
            }
        }
    }
    let decode_all = match tokenizer.decode(ids, true) {
        Ok(text) => J::str(text),
        Err(err) => obj! {"error" => err.to_string()},
    };
    let matches_decode = error.is_null()
        && matches!(&decode_all, J::Str(text) if *text == emitted);
    J::obj(vec![
        ("source".into(), source),
        ("ids".into(), ids.to_vec().into()),
        ("steps".into(), J::Arr(steps)),
        ("error".into(), error),
        ("reassembled".into(), J::str(emitted)),
        ("decode_all".into(), decode_all),
        ("matches_decode".into(), matches_decode.into()),
    ])
}
