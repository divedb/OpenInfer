//! Golden-fixture harness for the C++ rewrite of Infire.
//!
//! The harness drives the frozen Rust reference in `infire/` through its
//! **public API only** and writes versioned JSON fixtures under
//! `tests/golden/`. See `tests/golden/README.md` for the fixture catalogue.

pub mod batch_traces;
pub mod bf16;
pub mod chat;
pub mod config;
pub mod corpus;
pub mod e2e;
pub mod fixtures;
pub mod json;
pub mod kernel_launch;
pub mod kv_pages;
pub mod meta;
pub mod reference;
pub mod rng;
pub mod rope;
pub mod schema;
pub mod tokenizer;
pub mod util;

/// The `arch.rs` copy refers to `crate::TOKENS_PER_PAGE`.
pub use infire::TOKENS_PER_PAGE;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fixtures::FixtureSet;
use meta::ReferenceMeta;
use util::Result;

/// One fixture generator: a stable name and a function adding files to a set.
pub struct Generator {
    pub name: &'static str,
    pub description: &'static str,
    pub run: fn(&mut Context) -> Result<()>,
}

/// Inputs shared by all generators.
pub struct Context {
    pub reference: ReferenceMeta,
    /// Root of the repository containing `infire/` and `reference/`.
    pub repo_root: PathBuf,
    /// The frozen reference checkout.
    pub reference_dir: PathBuf,
    /// Extra `tokenizer.json` files (`name`, `path`) for the tokenizer and
    /// chat generators. Real checkpoints are not part of the repository; pass
    /// their tokenizer files to extend the fixtures.
    pub extra_tokenizers: Vec<(String, PathBuf)>,
    pub fixtures: FixtureSet,
}

impl Context {
    pub fn new(
        reference_dir: &Path,
        repo_root: &Path,
        extra_tokenizers: Vec<(String, PathBuf)>,
    ) -> Result<Self> {
        Ok(Self {
            reference: ReferenceMeta::collect(reference_dir, repo_root)?,
            repo_root: repo_root.to_path_buf(),
            reference_dir: reference_dir.to_path_buf(),
            extra_tokenizers,
            fixtures: FixtureSet::new(),
        })
    }
}

/// Every generator, in execution order.
pub fn generators() -> Vec<Generator> {
    vec![
        Generator {
            name: "rng",
            description: "ChaCha20Rng streams, seed_from_u64 state and rand 0.9 f32 draws",
            run: rng::generate,
        },
        Generator {
            name: "bf16",
            description: "half::bf16 conversions (f32 vectors, all 2^16 widenings and round trips) and comparisons",
            run: bf16::generate,
        },
        Generator {
            name: "config",
            description: "ModelConfig dumps and ModelBundle tensor inventories",
            run: config::generate,
        },
        Generator {
            name: "kv-pages",
            description: "KVPageManager first-fit and aligned allocation sequences",
            run: kv_pages::generate,
        },
        Generator {
            name: "rope",
            description: "RoPE factors and YaRN concentration (verbatim copy of rope.rs)",
            run: rope::generate,
        },
        Generator {
            name: "chat",
            description: "chat-template renders with an injected date, tool-call extraction",
            run: chat::generate,
        },
        Generator {
            name: "tokenizer",
            description: "encode/decode, single-id and stream-decode fixtures per tokenizer",
            run: tokenizer::generate,
        },
        Generator {
            name: "schema",
            description: "Prompt parsing, tokenisation outcomes, response shapes, e2e golden prompts",
            run: schema::generate,
        },
        Generator {
            name: "kernel-launch-table",
            description: "gpu! launch sites, KernelLauncher impls, Llama 3 dense launch tuples",
            run: kernel_launch::generate,
        },
        Generator {
            name: "batch-traces",
            description: "scripted Batcher scenarios: every executor call, batch row and token",
            run: batch_traces::generate,
        },
    ]
}

/// Result of a generation run.
pub struct Generated {
    pub fixtures: FixtureSet,
    pub reference: ReferenceMeta,
}

/// Runs the named generators (`names` empty selects all) into one fixture set.
pub fn generate(
    reference_dir: &Path,
    repo_root: &Path,
    extra_tokenizers: Vec<(String, PathBuf)>,
    names: &[&str],
) -> Result<Generated> {
    let generators = generators();
    let selected: Vec<&Generator> = if names.is_empty() {
        generators.iter().collect()
    } else {
        let mut selected = Vec::new();
        for name in names {
            let generator = generators
                .iter()
                .find(|g| g.name == *name)
                .ok_or_else(|| util::HarnessError(format!(
                    "unknown generator {name:?}; available: {}",
                    generators.iter().map(|g| g.name).collect::<Vec<_>>().join(", ")
                )))?;
            selected.push(generator);
        }
        selected
    };
    let mut context = Context::new(reference_dir, repo_root, extra_tokenizers)?;
    for generator in selected {
        (generator.run)(&mut context)?;
    }
    Ok(Generated {
        fixtures: context.fixtures,
        reference: context.reference,
    })
}

/// Per-file byte counts of a fixture set, for the CLI summary.
pub fn file_sizes(fixtures: &FixtureSet) -> BTreeMap<String, usize> {
    fixtures
        .files()
        .iter()
        .map(|(path, bytes)| (path.clone(), bytes.len()))
        .collect()
}
