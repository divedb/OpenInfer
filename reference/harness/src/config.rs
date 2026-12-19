//! `ModelConfig` and `ModelBundle` fixtures through the public API of
//! `infire-model-bundle`.
//!
//! `ModelConfig::parse` is `pub(crate)`, so every config is parsed by writing a
//! temporary bundle directory (`config.json`, the llama3 mock tokenizer and the
//! llama3 mock weights) and calling `ModelBundle::open`, exactly as the server
//! does for a model directory.

use std::path::Path;

use infire_model_bundle::{ModelBundle, ModelConfig, RopeScalingConfig};
use serde_json::{Value, json};

use crate::json::J;
use crate::util::HarnessError;
use crate::{Context, Result, ensure, obj};

const CONFIG_PATH: &str = "config/model_config.json";
const BUNDLE_PATH: &str = "config/model_bundle.json";

const MOCK_LLAMA3: &str = "infire-model-bundle/tests/llama3-mock-bundle";
const MOCK_LLAMA4: &str = "infire-model-bundle/tests/llama4-mock-bundle";

/// A `config.json` to parse, with the reason it is in the set.
pub struct ConfigCase {
    pub name: &'static str,
    pub json: Value,
    pub note: &'static str,
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    let reference = ctx.reference_dir.clone();
    generate_config(ctx, &reference)?;
    generate_bundle(ctx, &reference)
}

fn generate_config(ctx: &mut Context, reference: &Path) -> Result<()> {
    let mut cases = Vec::new();
    for case in config_cases() {
        let input = serde_json::to_string_pretty(&case.json).unwrap() + "\n";
        let parsed = parse_config(reference, &input);
        let outcome = match parsed {
            Ok(config) => obj! {
                "ok" => true,
                "config" => dump_config(&config),
            },
            Err(err) => obj! {
                "ok" => false,
                "error" => error_json(&err),
            },
        };
        let mut record = obj! {
            "name" => case.name,
            "note" => case.note,
            "input_json" => input,
        };
        if let J::Obj(pairs) = &mut record {
            match outcome {
                J::Obj(mut fields) => pairs.append(&mut fields),
                _ => unreachable!("outcome is an object"),
            }
        }
        cases.push(record);
    }

    // The mock bundles' own config files, byte for byte.
    for (name, dir) in [
        ("mock_llama3_bundle_config", MOCK_LLAMA3),
        ("mock_llama4_bundle_config", MOCK_LLAMA4),
    ] {
        let input = crate::util::read_reference_text(reference, &format!("{dir}/config.json"))?;
        let mut record = obj! {
            "name" => name,
            "note" => "config.json of the reference mock bundle, parsed through ModelBundle::open",
            "input_json" => input.clone(),
        };
        match parse_config(reference, &input) {
            Ok(config) => record = merge(record, obj! {"ok" => true, "config" => dump_config(&config)}),
            Err(err) => record = merge(record, obj! {"ok" => false, "error" => error_json(&err)}),
        }
        cases.push(record);
    }

    let ok = cases
        .iter()
        .filter(|case| matches!(case, J::Obj(pairs) if pairs.contains(&("ok".to_string(), J::Bool(true)))))
        .count();
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.config.model_config/1")),
        ("source".into(), J::str("infire/infire-model-bundle/src/model_config.rs")),
        (
            "semantics".into(),
            obj! {
                "input_json" => "The exact text given to the parser. Floats are parsed from this text, so the C++ port must parse the same text.",
                "parsing" => "ModelBundle::open on a temporary directory holding input_json as config.json, the llama3 mock tokenizer.json and the llama3 mock weights. This is the only public route to ModelConfig::parse, which tries the nested text_config first and falls back to the flat config, then parses the Kimi K2 fields separately.",
                "synthetic_configs" => "Real-model values follow the published Hugging Face configs where known, with every field ModelConfig requires (attention_dropout, rms_norm_eps, use_cache, ...). They have not been checked against the parity checkpoints (roadmap Q-05).",
                "config.*" => "Every public field of ModelConfig in struct order. f32 fields are {bits, value}; `bits` (0x-prefixed IEEE-754) is the value to compare, `value` is Rust's shortest representation.",
                "config.debug" => "Rust Debug formatting of the parsed ModelConfig, for humans.",
                "config.derived" => "The public accessors of ModelConfig. `is_eos` is probed with a fixed token list. `rotary_dim` is reported as the string \"panics\" when the config is Kimi K2 without its Kimi fields, because the reference unwraps kimik2_specific there.",
                "error" => "`debug` is the Debug formatting of infire_model_bundle::Error and `message` its Display text. The C++ port must reject the same inputs; the message wording is documentation, not a contract.",
            },
        ),
        ("cases".into(), J::Arr(cases.clone())),
    ]);
    let cases_len = cases.len();
    ctx.fixtures.add(CONFIG_PATH, &fixture)?;
    ctx.fixtures.note(CONFIG_PATH, "cases", cases_len);
    ctx.fixtures.note(CONFIG_PATH, "parsed", ok);
    Ok(())
}

fn merge(mut base: J, extra: J) -> J {
    if let (J::Obj(base_pairs), J::Obj(extra_pairs)) = (&mut base, extra) {
        base_pairs.extend(extra_pairs);
    }
    base
}

/// Parses `input` as `config.json` through a temporary model bundle.
pub fn parse_config(
    reference: &Path,
    input: &str,
) -> std::result::Result<ModelConfig, infire_model_bundle::Error> {
    // An environment failure, not a property of the reference: never a fixture.
    let dir = tempfile::tempdir().expect("the harness needs a writable temporary directory");
    std::fs::write(dir.path().join("config.json"), input).unwrap();
    std::fs::copy(
        reference.join(MOCK_LLAMA3).join("tokenizer.json"),
        dir.path().join("tokenizer.json"),
    )
    .unwrap();
    std::fs::copy(
        reference.join(MOCK_LLAMA3).join("model0001.safetensors"),
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    ModelBundle::open(dir.path()).map(|bundle| bundle.config().clone())
}

fn error_json(err: &infire_model_bundle::Error) -> J {
    obj! {
        "debug" => format!("{err:?}"),
        "message" => err.to_string(),
    }
}

/// Every public field of `ModelConfig`, in struct order, plus its accessors.
pub fn dump_config(cfg: &ModelConfig) -> J {
    let mut eos_probes = Vec::new();
    let mut probes = vec![0u32, 1, cfg.vocab_size as u32, cfg.vocab_size as u32 - 1];
    probes.push(cfg.bos_token_id as u32);
    probes.extend(cfg.eos_token_id.iter().copied());
    probes.sort();
    probes.dedup();
    for token in probes {
        eos_probes.push(obj! {"token" => token, "is_eos" => cfg.is_eos(token)});
    }

    let rotary_dim = if cfg.is_kimi_k2() && cfg.kimik2_specific.is_none() {
        J::str("panics")
    } else {
        cfg.rotary_dim().into()
    };

    let llama3 = J::opt(
        cfg.llama3_specific
            .map(|c| obj! {"tie_word_embeddings" => c.tie_word_embeddings}),
    );
    let llama4 = J::opt(cfg
        .llama4_specific
        .map(|c| {
            obj! {
                "attention_chunk_size" => c.attention_chunk_size,
                "interleave_moe_layer_step" => c.interleave_moe_layer_step,
                "intermediate_size_mlp" => c.intermediate_size_mlp,
                "num_experts_per_tok" => c.num_experts_per_tok,
                "num_local_experts" => c.num_local_experts,
                "output_router_logits" => c.output_router_logits,
                "router_aux_loss_coef" => J::F32(c.router_aux_loss_coef),
                "router_jitter_noise" => J::F32(c.router_jitter_noise),
                "use_qk_norm" => c.use_qk_norm,
            }
        }));
    let kimi = J::opt(cfg
        .kimik2_specific
        .map(|c| {
            obj! {
                "q_lora_rank" => c.q_lora_rank,
                "kv_lora_rank" => c.kv_lora_rank,
                "qk_rope_head_dim" => c.qk_rope_head_dim,
                "qk_nope_head_dim" => c.qk_nope_head_dim,
                "v_head_dim" => c.v_head_dim,
                "n_routed_experts" => c.n_routed_experts,
                "n_shared_experts" => c.n_shared_experts,
                "moe_intermediate_size" => c.moe_intermediate_size,
                "num_experts_per_tok" => c.num_experts_per_tok,
                "first_k_dense_replace" => c.first_k_dense_replace,
                "scoring_func" => format!("{:?}", c.scoring_func),
                "routed_scaling_factor" => J::F32(c.routed_scaling_factor),
                "norm_topk_prob" => c.norm_topk_prob,
            }
        }));
    let rope_scaling = match cfg.rope_scaling {
        None => J::Null,
        Some(RopeScalingConfig::Llama3(c)) => obj! {
            "variant" => "Llama3",
            "factor" => J::F32(c.factor),
            "low_freq_factor" => J::F32(c.low_freq_factor),
            "high_freq_factor" => J::F32(c.high_freq_factor),
            "original_max_position_embeddings" => c.original_max_position_embeddings,
        },
        Some(RopeScalingConfig::Yarn(c)) => obj! {
            "variant" => "Yarn",
            "beta_fast" => J::F32(c.beta_fast),
            "beta_slow" => J::F32(c.beta_slow),
            "factor" => J::F32(c.factor),
            "mscale" => J::F32(c.mscale),
            "mscale_all_dim" => J::F32(c.mscale_all_dim),
            "original_max_position_embeddings" => c.original_max_position_embeddings,
        },
    };

    let fields = obj! {
        "model_type" => format!("{:?}", cfg.model_type),
        "attention_dropout" => J::F32(cfg.attention_dropout),
        "bos_token_id" => cfg.bos_token_id,
        "eos_token_id" => cfg.eos_token_id.clone(),
        "head_dim" => cfg.head_dim,
        "hidden_act" => format!("{:?}", cfg.hidden_act),
        "hidden_size" => cfg.hidden_size,
        "initializer_range" => J::F32(cfg.initializer_range),
        "intermediate_size" => cfg.intermediate_size,
        "max_position_embeddings" => cfg.max_position_embeddings,
        "mlp_bias" => cfg.mlp_bias,
        "num_attention_heads" => cfg.num_attention_heads,
        "num_hidden_layers" => cfg.num_hidden_layers,
        "num_key_value_heads" => cfg.num_key_value_heads,
        "rms_norm_eps" => J::F32(cfg.rms_norm_eps),
        "rope_scaling" => rope_scaling,
        "rope_theta" => J::F32(cfg.rope_theta),
        "torch_dtype" => format!("{:?}", cfg.torch_dtype),
        "torch_dtype_byte_size" => cfg.torch_dtype.byte_size(),
        "use_cache" => cfg.use_cache,
        "vocab_size" => cfg.vocab_size,
        "llama3_specific" => llama3,
        "llama4_specific" => llama4,
        "kimik2_specific" => kimi,
    };
    let derived = obj! {
        "is_llama3" => cfg.is_llama3(),
        "is_llama4" => cfg.is_llama4(),
        "is_kimi_k2" => cfg.is_kimi_k2(),
        "head_dim" => cfg.head_dim(),
        "rotary_dim" => rotary_dim,
        "nope_layer_interval" => cfg.nope_layer_interval(),
        "use_qk_norm" => cfg.use_qk_norm(),
        "num_local_experts" => cfg.num_local_experts(),
        "num_experts_per_tok" => cfg.num_experts_per_tok(),
        "intermediate_size_mlp" => cfg.intermediate_size_mlp(),
        "tie_word_embeddings" => cfg.tie_word_embeddings(),
        "is_eos_probes" => eos_probes,
    };
    obj! {
        "fields" => fields,
        "derived" => derived,
        "debug" => format!("{cfg:?}"),
    }
}

fn llama3_base() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 128000,
        "eos_token_id": [128001, 128008, 128009],
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "max_position_embeddings": 131072,
        "mlp_bias": false,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3"
        },
        "rope_theta": 500000.0,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.42.3",
        "use_cache": true,
        "vocab_size": 128256
    })
}

fn llama4_text_config() -> Value {
    json!({
        "_attn_implementation_autoset": true,
        "attention_bias": false,
        "attention_chunk_size": 8192,
        "attention_dropout": 0.0,
        "bos_token_id": 200000,
        "eos_token_id": [200001, 200007, 200008],
        "for_llm_compressor": false,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "interleave_moe_layer_step": 1,
        "intermediate_size": 8192,
        "intermediate_size_mlp": 16384,
        "max_position_embeddings": 10485760,
        "model_type": "llama4_text",
        "no_rope_layers": [],
        "num_attention_heads": 40,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 48,
        "num_key_value_heads": 8,
        "num_local_experts": 16,
        "output_router_logits": false,
        "pad_token_id": 200018,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 16.0,
            "high_freq_factor": 1.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3"
        },
        "rope_theta": 500000.0,
        "router_aux_loss_coef": 0.001,
        "router_jitter_noise": 0.0,
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "use_qk_norm": true,
        "vocab_size": 202048
    })
}

fn kimi_fields() -> Value {
    json!({
        "first_k_dense_replace": 1,
        "kv_lora_rank": 512,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "norm_topk_prob": true,
        "num_experts_per_tok": 8,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "v_head_dim": 128
    })
}

fn kimi_base() -> Value {
    json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 163840,
        "eos_token_id": 163840,
        "hidden_act": "silu",
        "hidden_size": 7168,
        "initializer_range": 0.02,
        "intermediate_size": 18432,
        "max_position_embeddings": 262144,
        "model_type": "kimi_k2",
        "num_attention_heads": 64,
        "num_hidden_layers": 61,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 32,
            "mscale": 1.0,
            "mscale_all_dim": 16,
            "original_max_position_embeddings": 4096,
            "rope_type": "yarn"
        },
        "rope_theta": 50000.0,
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "vocab_size": 163840
    })
}

/// Removes a key with dotted path support (`"rope_scaling.factor"`).
fn remove(value: &mut Value, path: &str) {
    let mut parts = path.split('.').peekable();
    let mut current = value;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            if let Some(map) = current.as_object_mut() {
                map.remove(part);
            }
            return;
        }
        current = current.as_object_mut().unwrap().get_mut(part).unwrap();
    }
}


/// The synthetic configs. Real-model values follow the published Hugging Face
/// `config.json` files of the supported checkpoints; edge cases cover every
/// parsing rule of `model_config.rs`.
pub fn config_cases() -> Vec<ConfigCase> {
    let mut v = llama3_base();
    v["num_hidden_layers"] = json!(80);
    v["hidden_size"] = json!(8192);
    v["num_attention_heads"] = json!(64);
    v["intermediate_size"] = json!(28672);
    let llama3_70b = v;

    let mut v = llama3_base();
    v["hidden_size"] = json!(2048);
    v["intermediate_size"] = json!(8192);
    v["num_hidden_layers"] = json!(16);
    v["tie_word_embeddings"] = json!(true);
    v["rope_scaling"]["factor"] = json!(32.0);
    let llama3_2_1b = v;

    let mut v = llama3_base();
    remove(&mut v, "rope_scaling");
    v["max_position_embeddings"] = json!(8192);
    let llama3_no_scaling = v;

    let mistral = json!({
        "architectures": ["MistralForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "max_position_embeddings": 32768,
        "model_type": "mistral",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 1000000.0,
        "sliding_window": null,
        "dtype": "bfloat16",
        "use_cache": true,
        "vocab_size": 32768
    });

    let llama4_scout = json!({
        "architectures": ["Llama4ForConditionalGeneration"],
        "boi_token_index": 200080,
        "eoi_token_index": 200081,
        "image_token_index": 200092,
        "model_type": "llama4",
        "text_config": llama4_text_config(),
        "torch_dtype": "bfloat16",
        "vision_config": {"model_type": "llama4_vision_model", "hidden_size": 1408}
    });

    let mut text = llama4_text_config();
    text["intermediate_size_mlp"] = json!(8192);
    text["num_local_experts"] = json!(128);
    text["num_experts_per_tok"] = json!(2);
    let llama4_maverick = json!({
        "architectures": ["Llama4ForConditionalGeneration"],
        "model_type": "llama4",
        "text_config": text
    });

    let mut v = kimi_base();
    v.as_object_mut().unwrap().extend(kimi_fields().as_object().unwrap().clone());
    let kimi_flat = v;

    let mut v = kimi_base();
    v.as_object_mut().unwrap().extend(kimi_fields().as_object().unwrap().clone());
    remove(&mut v, "routed_scaling_factor");
    remove(&mut v, "norm_topk_prob");
    v["scoring_func"] = json!("softmax");
    let kimi_defaults = v;

    let mut v = kimi_base();
    v["max_position_embeddings"] = json!(4096);
    v.as_object_mut().unwrap().extend(kimi_fields().as_object().unwrap().clone());
    let kimi_yarn_inactive = v;

    let mut v = llama3_base();
    remove(&mut v, "rope_scaling");
    v["rope_scaling"] = json!({
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 32,
        "mscale": 1.0,
        "mscale_all_dim": 16,
        "original_max_position_embeddings": 4096,
        "rope_type": "yarn"
    });
    let llama3_yarn = v;

    let mut v = llama3_base();
    v["rope_scaling"]["original_max_position_embeddings"] = json!(131072);
    let llama3_scaling_inactive = v;

    let mut v = llama3_base();
    v["head_dim"] = json!(64);
    let llama3_head_dim_explicit = v;

    let mut v = llama3_base();
    v["mlp_bias"] = json!(true);
    let llama3_mlp_bias_true = v;

    let mut v = llama3_base();
    v["eos_token_id"] = json!(128001);
    let eos_single_value = v;

    let mut v = llama3_base();
    remove(&mut v, "torch_dtype");
    v["dtype"] = json!("float16");
    let dtype_alias_float16 = v;

    let mut v = llama3_base();
    v["torch_dtype"] = json!("uint8");
    let torch_dtype_uint8 = v;

    let mut v = llama3_base();
    v["torch_dtype"] = json!("u8");
    let torch_dtype_u8_unknown = v;

    let mut v = llama3_base();
    v.as_object_mut().unwrap().extend(
        llama4_text_config()
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| {
                matches!(
                    k.as_str(),
                    "attention_chunk_size"
                        | "interleave_moe_layer_step"
                        | "intermediate_size_mlp"
                        | "num_experts_per_tok"
                        | "num_local_experts"
                        | "output_router_logits"
                        | "router_aux_loss_coef"
                        | "router_jitter_noise"
                        | "use_qk_norm"
                )
            })
            .map(|(k, val)| (k.clone(), val.clone())),
    );
    let llama3_with_llama4_fields = v;

    let mut v = llama3_with_llama4_fields.clone();
    remove(&mut v, "router_jitter_noise");
    let llama4_specific_partial = v;

    let mut v = llama3_base();
    v["model_type"] = json!("llama4_text");
    remove(&mut v, "tie_word_embeddings");
    let llama4_without_specific_fields = v;

    let kimi_without_kimi_fields = kimi_base();

    let mut text = kimi_base();
    text.as_object_mut().unwrap().extend(kimi_fields().as_object().unwrap().clone());
    let kimi_nested = json!({"model_type": "kimi_k2", "text_config": text});

    let mut v = llama3_base();
    v["text_config"] = json!({"n_layers": 4});
    let nested_partial_falls_back_to_flat = v;

    let mut v = llama3_base();
    v["model_type"] = json!("qwen3");
    let unknown_model_type = v;

    let mut v = llama3_base();
    v["hidden_act"] = json!("gelu");
    let unknown_hidden_act = v;

    let mut v = llama3_base();
    remove(&mut v, "use_cache");
    let missing_use_cache = v;

    let mut v = llama3_base();
    remove(&mut v, "rms_norm_eps");
    let missing_rms_norm_eps = v;

    let mut v = llama3_base();
    remove(&mut v, "rope_scaling");
    v["rope_scaling"] = json!({
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 32,
        "original_max_position_embeddings": 4096,
        "rope_type": "yarn"
    });
    let rope_scaling_yarn_missing_mscale = v;

    let mut v = llama3_base();
    v["rope_scaling"] = json!({"rope_type": "llama3"});
    let rope_scaling_unknown_shape = v;

    let mut v = llama3_base();
    v["eos_token_id"] = json!([128001, "128008"]);
    let eos_not_a_number_list = v;

    let mut v = llama3_base();
    v["torch_dtype"] = json!("int4");
    let unknown_torch_dtype = v;

    let mut v = llama3_base();
    v["mlp_bias"] = json!("false");
    let mlp_bias_string = v;

    let mut v = llama3_base();
    v["num_hidden_layers"] = json!(32.5);
    let layers_not_an_integer = v;

    let mut v = llama3_base();
    v["head_dim"] = json!(-1);
    let head_dim_negative = v;

    let mut v = llama3_base();
    v["model_type"] = json!("gemma");
    v["text_config"] = json!({"model_type": "gemma"});
    let nested_and_flat_both_invalid = v;

    let mut v = llama3_base();
    v["text_config"] = json!({"model_type": "gemma"});
    let nested_invalid_flat_valid = v;

    vec![
        ConfigCase { name: "llama3_1_8b_instruct", json: llama3_base(), note: "Llama 3.1 8B Instruct config.json (flat, llama3 rope scaling, eos list)" },
        ConfigCase { name: "llama3_1_70b_instruct", json: llama3_70b, note: "Llama 3.1 70B Instruct" },
        ConfigCase { name: "llama3_2_1b", json: llama3_2_1b, note: "Llama 3.2 1B: tied embeddings, factor 32 (small model for SM80 tests)" },
        ConfigCase { name: "llama3_no_rope_scaling", json: llama3_no_scaling, note: "rope_scaling absent" },
        ConfigCase { name: "mistral_7b_instruct_v0_3", json: mistral, note: "model_type mistral (Llama code path), single eos value, `dtype` alias, no mlp_bias" },
        ConfigCase { name: "llama4_scout", json: llama4_scout, note: "Llama 4 Scout: nested text_config, head_dim set" },
        ConfigCase { name: "llama4_maverick", json: llama4_maverick, note: "Llama 4 Maverick: 128 experts, 2 per token" },
        ConfigCase { name: "kimi_k2_flat", json: kimi_flat, note: "Kimi K2 with all fields at the top level, YaRN rope scaling active" },
        ConfigCase { name: "kimi_k2_nested_text_config", json: kimi_nested, note: "Kimi K2 with the language model config nested under text_config" },
        ConfigCase { name: "kimi_k2_defaults", json: kimi_defaults, note: "routed_scaling_factor and norm_topk_prob omitted (defaults 1.0 / true), softmax scoring" },
        ConfigCase { name: "kimi_k2_yarn_inactive", json: kimi_yarn_inactive, note: "original_max_position_embeddings equals max_position_embeddings, so YaRN scaling is inactive" },
        ConfigCase { name: "llama3_yarn_scaling", json: llama3_yarn, note: "untagged rope_scaling resolves to the Yarn variant" },
        ConfigCase { name: "llama3_rope_scaling_inactive", json: llama3_scaling_inactive, note: "original_max_position_embeddings equals max_position_embeddings" },
        ConfigCase { name: "llama3_head_dim_explicit", json: llama3_head_dim_explicit, note: "head_dim given explicitly (64) and different from hidden_size / heads" },
        ConfigCase { name: "llama3_mlp_bias_true", json: llama3_mlp_bias_true, note: "mlp_bias Some(true)" },
        ConfigCase { name: "eos_single_value", json: eos_single_value, note: "eos_token_id is a single value" },
        ConfigCase { name: "dtype_alias_float16", json: dtype_alias_float16, note: "torch_dtype absent, `dtype` alias used" },
        ConfigCase { name: "torch_dtype_uint8", json: torch_dtype_uint8, note: "a dtype that parses but cannot be executed" },
        ConfigCase { name: "torch_dtype_u8_unknown", json: torch_dtype_u8_unknown, note: "the serde names are uint8, not u8" },
        ConfigCase { name: "llama3_with_llama4_fields", json: llama3_with_llama4_fields, note: "llama3 config carrying a complete set of Llama 4 fields" },
        ConfigCase { name: "llama4_specific_partial", json: llama4_specific_partial, note: "Llama 4 fields present but incomplete" },
        ConfigCase { name: "llama4_without_specific_fields", json: llama4_without_specific_fields, note: "model_type llama4_text without any Llama 4 field or tie_word_embeddings" },
        ConfigCase { name: "kimi_without_kimi_fields", json: kimi_without_kimi_fields, note: "model_type kimi_k2 without the Kimi fields" },
        ConfigCase { name: "nested_partial_falls_back_to_flat", json: nested_partial_falls_back_to_flat, note: "text_config exists but is not a valid config, so the flat top-level config is used" },
        ConfigCase { name: "nested_invalid_flat_valid", json: nested_invalid_flat_valid, note: "text_config has an unsupported model_type, the top-level config is valid" },
        ConfigCase { name: "unknown_model_type", json: unknown_model_type, note: "unsupported model_type" },
        ConfigCase { name: "unknown_hidden_act", json: unknown_hidden_act, note: "only silu is accepted" },
        ConfigCase { name: "missing_use_cache", json: missing_use_cache, note: "required field absent" },
        ConfigCase { name: "missing_rms_norm_eps", json: missing_rms_norm_eps, note: "required field absent" },
        ConfigCase { name: "rope_scaling_yarn_missing_mscale", json: rope_scaling_yarn_missing_mscale, note: "matches neither the Llama3 nor the Yarn variant" },
        ConfigCase { name: "rope_scaling_unknown_shape", json: rope_scaling_unknown_shape, note: "only rope_type" },
        ConfigCase { name: "eos_not_a_number_list", json: eos_not_a_number_list, note: "eos_token_id list with a string" },
        ConfigCase { name: "unknown_torch_dtype", json: unknown_torch_dtype, note: "torch_dtype int4 is not a DType" },
        ConfigCase { name: "mlp_bias_string", json: mlp_bias_string, note: "wrong JSON type" },
        ConfigCase { name: "layers_not_an_integer", json: layers_not_an_integer, note: "fractional integer field" },
        ConfigCase { name: "head_dim_negative", json: head_dim_negative, note: "negative usize" },
        ConfigCase { name: "nested_and_flat_both_invalid", json: nested_and_flat_both_invalid, note: "neither text_config nor the top-level config parses" },
    ]
}

fn generate_bundle(ctx: &mut Context, reference: &Path) -> Result<()> {
    let mut bundles = Vec::new();
    for (name, dir) in [
        ("llama3_mock_bundle", MOCK_LLAMA3),
        ("llama4_mock_bundle", MOCK_LLAMA4),
    ] {
        let bundle = ModelBundle::open(reference.join(dir)).map_err(|err| HarnessError(format!("{err}")))?;
        bundles.push(obj! {
            "name" => name,
            "path" => format!("infire/{dir}"),
            "size" => bundle.size(),
            "config_debug" => format!("{:?}", bundle.config()),
            "tensors" => tensor_inventory(&bundle),
            "checked" => checked_tensors(&bundle)?,
        });
    }

    // Error categories of ModelBundle::open and of tensor access.
    let open_errors = obj! {
        "empty_directory" => open_error(reference, &[], None, &[]),
        "missing_config" => open_error(reference, &["tokenizer.json", "model.safetensors"], None, &[]),
        "missing_tokenizer" => open_error(reference, &["model.safetensors"], Some(llama3_base().to_string()), &[]),
        "missing_safetensors" => open_error(reference, &["tokenizer.json"], Some(llama3_base().to_string()), &[]),
        "invalid_config_json" => open_error(reference, &["tokenizer.json", "model.safetensors"], Some("{ not json".into()), &[]),
        "config_not_an_object" => open_error(reference, &["tokenizer.json", "model.safetensors"], Some("[1, 2]".into()), &[]),
    };

    // Chat-template discovery. `chat_template()` unwraps an Option, so a
    // bundle without a template panics; that is the reference behaviour.
    let templates = obj! {
        "tokenizer_config_json" => chat_template(reference, &[("tokenizer_config.json", r#"{"chat_template": "{{ bos_token }}"}"#)]),
        "chat_template_jinja" => chat_template(reference, &[("chat_template.jinja", "{{ messages | tojson }}")]),
        "tokenizer_config_without_template" => chat_template(reference, &[("tokenizer_config.json", r#"{"model_max_length": 4096}"#)]),
        "tokenizer_config_wrong_type" => chat_template(reference, &[("tokenizer_config.json", r#"{"chat_template": 5}"#)]),
        "tokenizer_config_invalid_json" => chat_template(reference, &[("tokenizer_config.json", "{ not json")]),
        "none" => chat_template(reference, &[]),
    };
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.config.model_bundle/1")),
        ("source".into(), J::str("infire/infire-model-bundle/src/{lib,safetensors,dtype,error}.rs")),
        (
            "semantics".into(),
            obj! {
                "tensors" => "ModelBundle::tensors() sorted by name: safetensors dtype (Debug), shape, byte size and, for bf16 tensors, the element bit patterns (u16 hex, four digits each).",
                "checked" => "ModelBundle::get_checked_tensor(name, shape) for the right shape, a wrong shape and an unknown name, plus Tensor::data() with the right and a wrong element type.",
                "open_errors" => "ModelBundle::open on temporary directories. `debug` and `message` are the Debug and Display texts of infire_model_bundle::Error.",
                "chat_templates" => "ModelBundle::chat_template() on temporary bundles with one template source each. A bundle with no usable template panics (`ok: false`). With both a tokenizer_config.json template and chat_template.jinja, the reference keeps whichever the directory iteration yields last and prints `Warning: multiple chat templates found`; that order is filesystem dependent and therefore not recorded.",
            },
        ),
        ("bundles".into(), J::Arr(bundles)),
        ("open_errors".into(), open_errors),
        ("chat_templates".into(), templates),
    ]);
    ctx.fixtures.add(BUNDLE_PATH, &fixture)?;
    ctx.fixtures.note(BUNDLE_PATH, "bundles", 2);
    Ok(())
}

fn tensor_inventory(bundle: &ModelBundle) -> J {
    let mut names: Vec<&String> = bundle.tensors().keys().collect();
    names.sort();
    J::Arr(
        names
            .into_iter()
            .map(|name| {
                let tensor = &bundle.tensors()[name];
                let data = if tensor.dtype() == safetensors::Dtype::BF16 {
                    J::str(
                        tensor
                            .data::<half::bf16>()
                            .unwrap()
                            .iter()
                            .map(|v| format!("{:04x}", v.to_bits()))
                            .collect::<String>(),
                    )
                } else {
                    J::Null
                };
                obj! {
                    "name" => tensor.name(),
                    "dtype" => format!("{:?}", tensor.dtype()),
                    "shape" => tensor.shape().to_vec(),
                    "byte_size" => tensor.byte_size(),
                    "bf16_bits" => data,
                }
            })
            .collect(),
    )
}

fn checked_tensors(bundle: &ModelBundle) -> Result<J> {
    let mut out = Vec::new();
    for (name, shape) in [
        ("tensor1", vec![2, 2]),
        ("tensor2", vec![2, 3]),
        ("tensor3", vec![1, 2]),
        ("tensor1", vec![2, 3]),
        ("tensor2", vec![6]),
        ("missing", vec![1]),
    ] {
        let outcome = match bundle.get_checked_tensor(name, &shape) {
            Ok(tensor) => match tensor.data::<half::bf16>() {
                Ok(data) => obj! {
                    "name" => name,
                    "shape" => shape,
                    "ok" => true,
                    "bf16_bits" => data.iter().map(|v| format!("{:04x}", v.to_bits())).collect::<String>(),
                },
                Err(err) => obj! {"name" => name, "shape" => shape, "ok" => false, "error" => error_json(&err)},
            },
            Err(err) => obj! {"name" => name, "shape" => shape, "ok" => false, "error" => error_json(&err)},
        };
        out.push(outcome);
    }
    let tensor = bundle.get_checked_tensor("tensor1", &[2, 2]).unwrap();
    let u8 = match tensor.data::<u8>() {
        Ok(_) => J::Null,
        Err(err) => error_json(&err),
    };
    let u32 = match tensor.data::<u32>() {
        Ok(_) => J::Null,
        Err(err) => error_json(&err),
    };
    ensure!(!u8.is_null() && !u32.is_null(), "bf16 tensor must reject u8 and u32 views");
    Ok(J::Arr(out))
}

/// `ModelBundle::open` on a temporary directory holding the named mock files
/// (`tokenizer.json`, `model.safetensors`), `config` as `config.json` and the
/// extra `(name, contents)` files.
fn open_error(
    reference: &Path,
    files: &[&str],
    config: Option<String>,
    extra: &[(&str, &str)],
) -> J {
    let dir = bundle_dir(reference, files, config, extra);
    match ModelBundle::open(dir.path()) {
        Ok(_) => obj! {"ok" => true},
        Err(err) => obj! {"ok" => false, "error" => error_json(&err)},
    }
}

fn bundle_dir(
    reference: &Path,
    files: &[&str],
    config: Option<String>,
    extra: &[(&str, &str)],
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temporary directory");
    for file in files {
        let source = if *file == "model.safetensors" { "model0001.safetensors" } else { file };
        std::fs::copy(reference.join(MOCK_LLAMA3).join(source), dir.path().join(file)).unwrap();
    }
    if let Some(config) = config {
        std::fs::write(dir.path().join("config.json"), config).unwrap();
    }
    for (name, contents) in extra {
        std::fs::write(dir.path().join(name), contents).unwrap();
    }
    dir
}

/// `ModelBundle::chat_template()` of a complete bundle plus `extra` files.
fn chat_template(reference: &Path, extra: &[(&str, &str)]) -> J {
    let dir = bundle_dir(
        reference,
        &["tokenizer.json", "model.safetensors"],
        Some(llama3_base().to_string()),
        extra,
    );
    let bundle = ModelBundle::open(dir.path()).unwrap();
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        bundle.chat_template().to_string()
    }));
    std::panic::set_hook(previous_hook);
    match result {
        Ok(template) => obj! {"ok" => true, "template" => template},
        Err(_) => obj! {"ok" => false, "panics" => true},
    }
}
