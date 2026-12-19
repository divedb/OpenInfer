//! KV page fixtures: scripted `KVPageManager` sequences through the public
//! crate, and the per-architecture KV geometry from the verbatim `arch.rs` copy.

use std::path::Path;

use infire::{KVCachePage, KVCacheSlot, KVPageManager};
use infire_model_bundle::{ModelConfig, ModelType};

use crate::json::J;
use crate::reference::arch::{KimiK2, KVCacheConfig, LLama3, LLama4};
use crate::{Context, Result, ensure, obj};

const PAGES_PATH: &str = "kv_pages/page_manager.json";
const GEOMETRY_PATH: &str = "kv_pages/kv_geometry.json";
const FP8_PATH: &str = "kv_pages/kimi_fp8_cache_env.json";

/// Page positions probed for the Llama 4 alignment rule.
const ALIGNMENT_POSITIONS: [usize; 10] = [0, 1, 63, 64, 127, 128, 8191, 8192, 8193, 16384];
/// `(position, prompt_len)` pairs probed for `cache_pages_required`.
const PAGE_GRID: &[(usize, usize)] = &[
    (0, 1),
    (0, 2),
    (0, 63),
    (0, 64),
    (0, 65),
    (0, 127),
    (0, 128),
    (0, 1000),
    (0, 8191),
    (0, 8192),
    (0, 8193),
    (0, 20000),
    (1, 63),
    (1, 64),
    (1, 65),
    (63, 1),
    (63, 2),
    (64, 1),
    (64, 64),
    (65, 127),
    (127, 2),
    (128, 128),
    (1000, 8192),
    (8191, 2),
    (8192, 1),
    (8192, 8192),
    (8193, 128),
    (16384, 200),
    (16385, 63),
    (32768, 65536),
];

const TP_SIZES: [usize; 5] = [1, 2, 4, 8, 0];

enum Op {
    ReserveSlot,
    DropSlot(usize),
    ReservePage(usize),
    DropPage(usize),
}

struct Scenario {
    name: &'static str,
    note: &'static str,
    max_slots: usize,
    page_cnt: usize,
    ops: Vec<Op>,
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    crate::reference::verify(&ctx.reference_dir)?;
    generate_pages(ctx)?;
    generate_geometry(ctx)?;
    generate_fp8_env(ctx)
}

fn generate_pages(ctx: &mut Context) -> Result<()> {
    let mut traces = Vec::new();
    let mut scenarios = scenarios();
    for scenario in scenarios.drain(..) {
        traces.push(obj! {
            "name" => scenario.name,
            "note" => scenario.note,
            "max_slots" => scenario.max_slots,
            "page_cnt" => scenario.page_cnt,
            "trace" => run_scenario(&scenario)?,
        });
    }
    let count = traces.len();
    let pages = J::obj(vec![
        ("schema".into(), J::str("infire.golden.kv.page_manager/1")),
        ("source".into(), J::str("infire/infire/src/cache.rs")),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "trace" => "One entry per operation on a fresh KVPageManager::new(max_slots, page_cnt). `result` is what the call handed out (null when the manager is exhausted) and `state` the manager after the operation.",
                "reserve_slot" => "KVPageManager::reserve_slot(): the first zero bit of the slot map. `handle` numbers the handles in acquisition order.",
                "reserve_page" => "KVPageManager::reserve_page_with_alignment(alignment): start at the first zero bit rounded up to a multiple of the alignment, then step by the alignment until a free run of that length exists.",
                "drop_slot / drop_page" => "The RAII handle is dropped: the slot bit, or the page range [page, page + alignment), is cleared.",
                "pages_available" => "KVPageManager::pages_avalable() (sic); is_empty and is_full are read after every operation.",
            },
        ),
        ("scenarios".into(), J::Arr(traces)),
    ]);
    ctx.fixtures.add(PAGES_PATH, &pages)?;
    ctx.fixtures.note(PAGES_PATH, "scenarios", count);
    Ok(())
}

fn run_scenario(scenario: &Scenario) -> Result<J> {
    let mut manager = KVPageManager::new(scenario.max_slots, scenario.page_cnt);
    let mut slots: Vec<Option<KVCacheSlot>> = Vec::new();
    let mut pages: Vec<Option<KVCachePage>> = Vec::new();
    let mut trace = Vec::new();
    for op in &scenario.ops {
        let (name, result) = match op {
            Op::ReserveSlot => (
                "reserve_slot",
                match manager.reserve_slot() {
                    Some(slot) => {
                        let handle = slots.len();
                        let index = slot.slot();
                        slots.push(Some(slot));
                        obj! {"handle" => handle, "slot" => index}
                    }
                    None => obj! {"handle" => J::Null},
                },
            ),
            Op::DropSlot(handle) => {
                let live = slots[*handle].take();
                ensure!(
                    live.is_some(),
                    "scenario {} drops a freed slot",
                    scenario.name
                );
                ("drop_slot", obj! {"handle" => *handle})
            }
            Op::ReservePage(alignment) => (
                "reserve_page",
                match manager.reserve_page_with_alignment(*alignment) {
                    Some(page) => {
                        let handle = pages.len();
                        let index = page.page();
                        pages.push(Some(page));
                        obj! {"handle" => handle, "page" => index, "alignment" => *alignment}
                    }
                    None => obj! {"handle" => J::Null, "alignment" => *alignment},
                },
            ),
            Op::DropPage(handle) => {
                let live = pages[*handle].take();
                ensure!(
                    live.is_some(),
                    "scenario {} drops a freed page",
                    scenario.name
                );
                ("drop_page", obj! {"handle" => *handle})
            }
        };
        trace.push(obj! {
            "op" => name,
            "result" => result,
            "state" => state(&manager),
        });
    }
    Ok(J::Arr(trace))
}

fn state(manager: &KVPageManager) -> J {
    obj! {
        "pages_available" => manager.pages_avalable(),
        "total_pages" => manager.total_pages(),
        "is_empty" => manager.is_empty(),
        "is_full" => manager.is_full(),
    }
}

fn scenarios() -> Vec<Scenario> {
    use Op::*;
    vec![
        Scenario {
            name: "slots_first_fit",
            note: "Slots are handed out from the lowest free index; freed slots are reused first.",
            max_slots: 4,
            page_cnt: 16,
            ops: vec![
                ReserveSlot,
                ReserveSlot,
                ReserveSlot,
                DropSlot(1),
                ReserveSlot,
                ReserveSlot,
                ReserveSlot,
                DropSlot(0),
                DropSlot(2),
                ReserveSlot,
                ReserveSlot,
                DropSlot(3),
                DropSlot(4),
                DropSlot(5),
                DropSlot(6),
            ],
        },
        Scenario {
            name: "single_slot",
            note: "One slot and one page.",
            max_slots: 1,
            page_cnt: 1,
            ops: vec![
                ReserveSlot,
                ReserveSlot,
                ReservePage(1),
                ReservePage(1),
                DropSlot(0),
                ReserveSlot,
                DropPage(0),
                ReservePage(1),
                DropSlot(1),
                DropPage(1),
            ],
        },
        Scenario {
            name: "zero_capacity",
            note: "An empty manager reports is_empty and is_full at once and hands out nothing.",
            max_slots: 0,
            page_cnt: 0,
            ops: vec![ReserveSlot, ReservePage(1), ReservePage(4)],
        },
        Scenario {
            name: "pages_first_fit",
            note: "Unaligned pages fill the lowest free page.",
            max_slots: 4,
            page_cnt: 8,
            ops: vec![
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                DropPage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                DropPage(0),
                ReservePage(1),
            ],
        },
        Scenario {
            name: "alignment_4_contiguous",
            note: "Aligned allocations start at multiples of the alignment.",
            max_slots: 4,
            page_cnt: 64,
            ops: vec![
                ReservePage(4),
                ReservePage(4),
                ReservePage(1),
                ReservePage(4),
                ReservePage(2),
                ReservePage(4),
            ],
        },
        Scenario {
            name: "alignment_4_skips_occupied_run",
            note: "The first zero bit lies inside a live run, so the search moves on to the next aligned free run.",
            max_slots: 4,
            page_cnt: 64,
            ops: vec![
                ReservePage(4),
                ReservePage(4),
                DropPage(0),
                ReservePage(1),
                ReservePage(4),
                ReservePage(1),
                ReservePage(4),
            ],
        },
        Scenario {
            name: "alignment_exhaustion",
            note: "Ten pages hold two 4-page runs; the third does not fit while unaligned pages still do.",
            max_slots: 2,
            page_cnt: 10,
            ops: vec![
                ReservePage(4),
                ReservePage(4),
                ReservePage(4),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                DropPage(0),
                ReservePage(4),
                ReservePage(2),
            ],
        },
        Scenario {
            name: "alignment_rounds_up_to_capacity",
            note: "Rounding the start up to the alignment can move it past the end of a small page map.",
            max_slots: 1,
            page_cnt: 3,
            ops: vec![
                ReservePage(1),
                ReservePage(1),
                ReservePage(4),
                ReservePage(2),
                DropPage(0),
                ReservePage(2),
            ],
        },
        Scenario {
            name: "alignment_8_and_1_interleaved",
            note: "Mixed alignments fragment the map.",
            max_slots: 6,
            page_cnt: 64,
            ops: vec![
                ReservePage(8),
                ReservePage(1),
                ReservePage(8),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                DropPage(0),
                ReservePage(8),
                ReservePage(4),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(1),
                ReservePage(8),
            ],
        },
        Scenario {
            name: "release_all_then_reuse",
            note: "Every handle is released and the whole map can be taken again.",
            max_slots: 3,
            page_cnt: 32,
            ops: vec![
                ReserveSlot,
                ReserveSlot,
                ReserveSlot,
                ReservePage(4),
                ReservePage(4),
                ReservePage(1),
                ReservePage(8),
                DropSlot(0),
                DropSlot(1),
                DropSlot(2),
                DropPage(0),
                DropPage(1),
                DropPage(2),
                DropPage(3),
                ReservePage(32),
                DropPage(4),
                ReservePage(32),
            ],
        },
        Scenario {
            name: "alignment_equals_capacity",
            note: "One allocation spanning the whole page map.",
            max_slots: 2,
            page_cnt: 16,
            ops: vec![
                ReservePage(16),
                ReservePage(16),
                ReservePage(1),
                DropPage(0),
                ReservePage(16),
            ],
        },
        Scenario {
            name: "alignment_larger_than_capacity",
            note: "An alignment beyond the page count can never be satisfied.",
            max_slots: 1,
            page_cnt: 16,
            ops: vec![ReservePage(32), ReservePage(1)],
        },
    ]
}

/// A config the `config` generator produced, parsed by the reference.
pub struct ParsedConfig {
    pub name: String,
    pub input_json: String,
    pub config: ModelConfig,
}

/// Parses the `config` generator's cases that the reference accepts.
pub fn parsed_configs(reference: &Path) -> Result<Vec<ParsedConfig>> {
    let mut out = Vec::new();
    for case in crate::config::config_cases() {
        let input = serde_json::to_string_pretty(&case.json).unwrap() + "\n";
        if let Ok(config) = crate::config::parse_config(reference, &input) {
            out.push(ParsedConfig {
                name: case.name.to_string(),
                input_json: input,
                config,
            });
        }
    }
    Ok(out)
}

fn generate_geometry(ctx: &mut Context) -> Result<()> {
    let configs = parsed_configs(&ctx.reference_dir)?;
    let mut rows = Vec::new();
    for parsed in &configs {
        let cfg = &parsed.config;
        rows.push(obj! {
            "config" => parsed.name.as_str(),
            "model_type" => format!("{:?}", cfg.model_type),
            "head_dim" => cfg.head_dim(),
            "torch_dtype_byte_size" => cfg.torch_dtype.byte_size(),
            "llama3" => geometry::<LLama3>(cfg, false),
            "llama4" => match (cfg.is_llama4(), cfg.llama4_specific.is_some()) {
                (true, true) => geometry::<LLama4>(cfg, true),
                (_, false) => J::str("panics: llama4_specific is None"),
                (false, _) => {
                    J::str("panics: nope_layer_interval is None for a non-llama4_text model_type")
                }
            },
            "kimi_k2" => match cfg.kimik2_specific {
                Some(_) => kimi_geometry(cfg)?,
                None => J::str("panics: kimik2_specific is None"),
            },
        });
    }
    let count = rows.len();
    let fixture = J::obj(vec![
        ("schema".into(), J::str("infire.golden.kv.geometry/1")),
        (
            "source".into(),
            J::str(
                "infire/infire/src/arch.rs (KVCacheConfig implementations); \
                 new_cuda_executor in infire/infire/src/cuda.rs selects the implementation",
            ),
        ),
        ("provenance".into(), J::str("verbatim_copy")),
        (
            "semantics".into(),
            obj! {
                "provenance" => "Computed by the harness's byte-identical copy of infire/src/arch.rs (verified on every generation), not by a call into the reference crate.",
                "architecture" => "new_cuda_executor serves model_type llama and mistral with LLama3, llama4_text with LLama4 and kimi_k2 with KimiK2, bf16 being the only executable dtype. All three columns are tabulated for every config; a column reads `panics` when the config lacks what that implementation unwraps (the Llama 4 implementation also requires model_type llama4_text for nope_layer_interval).",
                "alignment_probes" => "cache_page_alignment(cfg, position) for the listed positions. LLama3 and KimiK2 return the default 1; LLama4 returns nope_layer_interval (4) below attention_chunk_size and 1 from there on.",
                "pages_required" => "cache_pages_required(cfg, position, prompt_len) for every pair of the grid. LLama3 and KimiK2 use the default ceil(prompt_len / 64). LLama4 counts tokens below attention_chunk_size against every cache layer (nope_layer_interval pages per 64 tokens) and the rest against one.",
                "scratch_per_token" => "cache_scratch_width_per_token(cfg, tp) for tensor-parallel sizes 1, 2, 4, 8 and 0 (the reference applies tp.max(1)).",
                "kimi_k2.fp8" => "cache_key_bytes_per_token and cache_key_is_raw depend on INFIRE_KIMI_FP8_KV_CACHE; both settings are tabulated.",
            },
        ),
        ("alignment_probe_positions".into(), ALIGNMENT_POSITIONS.to_vec().into()),
        (
            "pages_required_grid".into(),
            J::Arr(
                PAGE_GRID
                    .iter()
                    .map(|(position, len)| J::Arr(vec![(*position).into(), (*len).into()]))
                    .collect(),
            ),
        ),
        ("tp_probe_sizes".into(), TP_SIZES.to_vec().into()),
        ("configs".into(), J::Arr(rows)),
    ]);
    ctx.fixtures.add(GEOMETRY_PATH, &fixture)?;
    ctx.fixtures.note(GEOMETRY_PATH, "configs", count);
    Ok(())
}

fn geometry<A: KVCacheConfig>(cfg: &ModelConfig, probe_alignment: bool) -> J {
    let alignment = if probe_alignment {
        J::Arr(
            ALIGNMENT_POSITIONS
                .iter()
                .map(|&position| A::cache_page_alignment(cfg, position).into())
                .collect(),
        )
    } else {
        A::cache_page_alignment(cfg, 0).into()
    };
    obj! {
        "cache_page_layers" => A::cache_page_layers(cfg),
        "cache_key_width" => A::cache_key_width(cfg),
        "cache_value_width" => A::cache_value_width(cfg),
        "cache_key_bytes_per_token" => A::cache_key_bytes_per_token(cfg),
        "cache_key_is_raw" => A::cache_key_is_raw(cfg),
        "cache_page_alignment" => alignment,
        "cache_scratch_width_per_token" => TP_SIZES
            .iter()
            .map(|&tp| A::cache_scratch_width_per_token(cfg, tp))
            .collect::<Vec<usize>>(),
        "cache_pages_required" => PAGE_GRID
            .iter()
            .map(|(position, len)| A::cache_pages_required(cfg, *position, *len))
            .collect::<Vec<usize>>(),
        "kv_cache_replicated" => A::kv_cache_replicated(),
    }
}

fn kimi_geometry(cfg: &ModelConfig) -> Result<J> {
    ensure!(
        cfg.model_type == ModelType::KimiK2,
        "Kimi K2 geometry is tabulated for kimi_k2 configs only"
    );
    let with_fp8 = |fp8: bool| {
        with_env(
            "INFIRE_KIMI_FP8_KV_CACHE",
            Some(if fp8 { "1" } else { "0" }),
            || (KimiK2::cache_key_bytes_per_token(cfg), KimiK2::cache_key_is_raw(cfg)),
        )
    };
    let (bytes_bf16, raw_bf16) = with_fp8(false);
    let (bytes_fp8, raw_fp8) = with_fp8(true);
    let mut geometry = geometry::<KimiK2>(cfg, false);
    if let J::Obj(pairs) = &mut geometry {
        for (key, value) in [
            (
                "cache_key_bytes_per_token",
                obj! {"fp8_disabled" => bytes_bf16, "fp8_enabled" => bytes_fp8},
            ),
            (
                "cache_key_is_raw",
                obj! {"fp8_disabled" => raw_bf16, "fp8_enabled" => raw_fp8},
            ),
        ] {
            let slot = pairs.iter_mut().find(|(k, _)| k == key).expect("field");
            slot.1 = value;
        }
    }
    Ok(geometry)
}

/// Runs `f` with the environment variable set to `value` (or removed), then
/// restores the previous value.
pub fn with_env<T>(name: &str, value: Option<&str>, f: impl FnOnce() -> T) -> T {
    let previous = std::env::var_os(name);
    // SAFETY: the generation phase is single-threaded, so no other thread reads
    // the environment while `f` runs.
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
    let out = f();
    // SAFETY: as above.
    unsafe {
        match previous {
            Some(previous) => std::env::set_var(name, previous),
            None => std::env::remove_var(name),
        }
    }
    out
}

/// `infire::kimi_fp8_cache_enabled()` is public and strict: it is the model for
/// the C++ `RuntimeOptions` env parsing (FR-M8).
fn generate_fp8_env(ctx: &mut Context) -> Result<()> {
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut cases = Vec::new();
    let mut rejected = 0;
    for value in [
        None,
        Some("0"),
        Some("1"),
        Some(""),
        Some("true"),
        Some("2"),
        Some("01"),
        Some(" 1"),
    ] {
        let outcome = with_env("INFIRE_KIMI_FP8_KV_CACHE", value, || {
            match std::panic::catch_unwind(|| infire::kimi_fp8_cache_enabled()) {
                Ok(enabled) => obj! {"value" => value, "panics" => false, "enabled" => enabled},
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    obj! {"value" => value, "panics" => true, "message" => message}
                }
            }
        });
        if matches!(&outcome, J::Obj(pairs) if pairs.contains(&("panics".to_string(), J::Bool(true))))
        {
            rejected += 1;
        }
        cases.push(outcome);
    }
    std::panic::set_hook(previous_hook);
    let fixture = J::obj(vec![
        (
            "schema".into(),
            J::str("infire.golden.env.kimi_fp8_cache/1"),
        ),
        (
            "source".into(),
            J::str("infire/infire/src/arch.rs::kimi_fp8_cache_enabled"),
        ),
        ("provenance".into(), J::str("public_api")),
        (
            "semantics".into(),
            obj! {
                "cases" => "infire::kimi_fp8_cache_enabled() with INFIRE_KIMI_FP8_KV_CACHE set to each value (null: unset). Any value other than 0 or 1 panics with the recorded message; the C++ port must reject the same values with an error naming the variable.",
            },
        ),
        ("cases".into(), J::Arr(cases)),
    ]);
    ctx.fixtures.add(FP8_PATH, &fixture)?;
    ctx.fixtures.note(FP8_PATH, "cases", 8);
    ctx.fixtures.note(FP8_PATH, "rejected", rejected);
    Ok(())
}
