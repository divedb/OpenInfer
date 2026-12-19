//! RoPE inverse-frequency tables and YaRN concentration factors.
//!
//! `infire::rope` is a private module, so the tables come from the harness's
//! byte-identical copy of `infire/src/rope.rs` (see `reference/`).

use crate::json::J;
use crate::reference::rope::{compute_rope_factors, rope_concentration_factor};
use crate::{Context, Result, ensure, obj};

const PATH: &str = "rope/rope_factors.json";

/// f32 values per line in the fixture.
const PER_LINE: usize = 16;

pub fn generate(ctx: &mut Context) -> Result<()> {
    crate::reference::verify(&ctx.reference_dir)?;
    let configs = crate::kv_pages::parsed_configs(&ctx.reference_dir)?;
    let mut rows = Vec::new();
    for parsed in &configs {
        let cfg = &parsed.config;
        let rotary_dim = if cfg.is_kimi_k2() && cfg.kimik2_specific.is_none() {
            // `rotary_dim()` unwraps kimik2_specific; the reference panics here.
            J::str("panics: kimik2_specific is None")
        } else {
            let factors = compute_rope_factors(cfg);
            let bits: Vec<u32> = factors.iter().map(|f| f.to_bits()).collect();
            ensure!(
                factors.len() == cfg.rotary_dim() / 2,
                "one factor per rotary dimension pair"
            );
            J::obj(vec![
                ("rotary_dim".into(), cfg.rotary_dim().into()),
                ("count".into(), factors.len().into()),
                ("bits_hex".into(), J::hex_u32_chunked(&bits, PER_LINE)),
                ("first_values".into(), J::Arr(
                    factors.iter().take(8).map(|f| J::F32(*f)).collect()
                )),
            ])
        };
        let concentration = rope_concentration_factor(cfg);
        rows.push(obj! {
            "config" => parsed.name.as_str(),
            "model_type" => format!("{:?}", cfg.model_type),
            "rope_theta" => J::F32(cfg.rope_theta),
            "rope_scaling_active" => scaling_active(cfg),
            "factors" => rotary_dim,
            "concentration_factor" => J::F32(concentration),
        });
    }
    let count = rows.len();
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.rope/1")),
        ("source".into(), J::str("infire/infire/src/rope.rs")),
        ("provenance".into(), J::str("verbatim_copy")),
        (
            "semantics".into(),
            obj! {
                "provenance" => "Computed by the harness's byte-identical copy of infire/src/rope.rs (verified on every generation), not by a call into the reference crate. Same compiler and libm as a local reference build.",
                "factors" => "compute_rope_factors(cfg): one f32 per rotary dimension pair, rotary_dim / 2 values. `bits_hex` lists the IEEE-754 bit patterns (8 hex digits each, most significant digit first); the C++ port must match them bit for bit.",
                "scaling" => "Scaling is applied only when rope_scaling is present and original_max_position_embeddings < max_position_embeddings (rope_scaling_active). Otherwise the factors are powf(rope_theta, -2i / rotary_dim).",
                "concentration_factor" => "rope_concentration_factor(cfg): the YaRN mscale_all_dim gain squared when YaRN scaling is active, else 1.0.",
                "expected" => "The reference unit test kimi_yarn_all_dimension_softmax_multiplier (kimi_mla_attention.rs) checks the Kimi value; the ported tests and this table must agree.",
            },
        ),
        ("configs".into(), J::Arr(rows)),
    ]);
    ctx.fixtures.add(PATH, &fixture)?;
    ctx.fixtures.note(PATH, "configs", count);
    Ok(())
}

fn scaling_active(cfg: &infire_model_bundle::ModelConfig) -> bool {
    match &cfg.rope_scaling {
        Some(scaling) => match scaling {
            infire_model_bundle::RopeScalingConfig::Llama3(c) => {
                c.original_max_position_embeddings < cfg.max_position_embeddings
            }
            infire_model_bundle::RopeScalingConfig::Yarn(c) => {
                c.original_max_position_embeddings < cfg.max_position_embeddings
            }
        },
        None => false,
    }
}
