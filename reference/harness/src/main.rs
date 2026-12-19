//! `infire-harness`: generates CPU golden fixtures from the Rust reference.
//!
//! Usage: `cargo run --release -p infire-harness -- [COMMAND] [--out DIR]`

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use infire_harness::util::Result;

#[derive(Parser, Debug)]
#[command(
    name = "infire-harness",
    about = "Golden-fixture harness for the Infire C++ rewrite (roadmap M00-T02)"
)]
struct Cli {
    #[command(flatten)]
    reference: ReferenceArgs,

    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args, Debug)]
struct ReferenceArgs {
    /// Frozen reference checkout (the `infire/` workspace).
    #[arg(long, global = true, default_value_t = default_reference_dir())]
    reference: String,

    /// Extra tokenizer for the tokenizer and chat fixtures, as `NAME=PATH`
    /// (repeatable). Real checkpoints are not in the repository.
    #[arg(long, global = true, value_parser = parse_named_path)]
    tokenizer: Vec<(String, PathBuf)>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Generate every fixture into a new directory.
    All {
        /// Output directory. Must be empty or absent.
        #[arg(long, default_value_t = default_out_dir())]
        out: String,
        /// Replace the directory if it already holds fixtures.
        #[arg(long)]
        force: bool,
    },
    /// Regenerate and compare with the committed fixtures under `--out`
    /// (every `*.json` file, including the manifest).
    Check {
        #[arg(long, default_value_t = default_out_dir())]
        out: String,
        /// Only run these generators (default: all).
        #[arg(long)]
        only: Vec<String>,
    },
    /// Generate one fixture family into a new directory.
    Generate {
        name: String,
        #[arg(long, default_value_t = default_out_dir())]
        out: String,
        #[arg(long)]
        force: bool,
    },
    /// List the fixture families and their sizes without writing.
    List,
}

fn default_reference_dir() -> String {
    infire_harness::util::default_reference_dir().display().to_string()
}

fn default_out_dir() -> String {
    let reference = infire_harness::util::default_reference_dir();
    infire_harness::util::repo_root(&reference)
        .join("tests/golden")
        .display()
        .to_string()
}

fn parse_named_path(value: &str) -> std::result::Result<(String, PathBuf), String> {
    let (name, path) = value
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=PATH, got {value:?}"))?;
    if name.is_empty() || path.is_empty() {
        return Err(format!("expected NAME=PATH, got {value:?}"));
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli) -> Result<()> {
    let reference_dir = PathBuf::from(&cli.reference.reference);
    let repo_root = infire_harness::util::repo_root(&reference_dir);
    // The downloaded model tokenizers are part of the fixtures when present;
    // an explicit --tokenizer wins over a discovered file with the same name.
    let mut extra_tokenizers = infire_harness::util::model_tokenizers();
    for (name, path) in &cli.reference.tokenizer {
        extra_tokenizers.retain(|(discovered, _)| discovered != name);
        extra_tokenizers.push((name.clone(), path.clone()));
    }

    match &cli.command {
        Command::List => {
            let generated =
                infire_harness::generate(&reference_dir, &repo_root, extra_tokenizers, &[])?;
            print_summary(&generated);
            Ok(())
        }
        Command::Generate { name, out, force } => {
            let generated = infire_harness::generate(
                &reference_dir,
                &repo_root,
                extra_tokenizers,
                &[name.as_str()],
            )?;
            write_or_replace(&generated, Path::new(out), *force)
        }
        Command::All { out, force } => {
            let generated =
                infire_harness::generate(&reference_dir, &repo_root, extra_tokenizers, &[])?;
            write_or_replace(&generated, Path::new(out), *force)
        }
        Command::Check { out, only } => {
            let names: Vec<&str> = only.iter().map(String::as_str).collect();
            let regenerated =
                infire_harness::generate(&reference_dir, &repo_root, extra_tokenizers.clone(), &names)?;
            let committed = read_committed(Path::new(out))?;
            // A regeneration without the downloaded model tokenizers would
            // report every real-tokenizer fixture as missing; say why instead.
            for name in ["llama3_1_8b", "llama4_scout", "kimi_k2"] {
                let in_committed = committed.files().contains_key(&format!("tokenizer/{name}/meta.json"));
                let available = extra_tokenizers.iter().any(|(n, _)| n == name);
                if in_committed && !available {
                    return Err(infire_harness::util::HarnessError(format!(
                        "tests/golden contains tokenizer/{name} but its tokenizer.json was not found \
                         (downloaded model tokenizers live under $INFIRE_MODELS_DIR or \
                         ~/.cache/openinfer/models, see tests/golden/README.md)"
                    )));
                }
            }
            // The manifest is derived from the set and from the reference
            // metadata; comparing it pins the reference commit and toolchain.
            let mut fresh = infire_harness::fixtures::FixtureSet::new();
            for (path, bytes) in regenerated.fixtures.files() {
                fresh.add_bytes(path, bytes.clone())?;
            }
            fresh.add_bytes(
                "manifest.json",
                regenerated
                    .fixtures
                    .manifest(&regenerated.reference)
                    .to_pretty()
                    .into_bytes(),
            )?;
            let diff = committed.diff(&fresh);
            if diff.is_empty() {
                println!(
                    "OK: {} committed files match a regeneration from reference {}",
                    committed.len() - 1,
                    regenerated.reference.commit()
                );
                return Ok(());
            }
            for (path, was, now) in &diff {
                match (was, now) {
                    (Some(_), None) => eprintln!("missing (only in committed): {path}"),
                    (None, Some(_)) => eprintln!("extra (only in regenerated): {path}"),
                    _ => eprintln!("changed: {path}"),
                }
            }
            Err(infire_harness::util::HarnessError(format!(
                "{} fixture file(s) differ from a fresh regeneration",
                diff.len()
            )))
        }
    }
}

fn write_or_replace(generated: &infire_harness::Generated, out: &Path, force: bool) -> Result<()> {
    if out.exists() {
        if !force {
            return Err(infire_harness::util::HarnessError(format!(
                "{} exists; pass --force to replace it",
                out.display()
            )));
        }
        // Replace through two renames so the tree never holds a half-written set.
        let staging = out.with_extension("staging");
        let retired = out.with_extension("old");
        for stale in [&staging, &retired] {
            if stale.exists() {
                std::fs::remove_dir_all(stale)?;
            }
        }
        generated.fixtures.write_to(&staging, &generated.reference)?;
        // Files the harness does not produce (the README, for example) are
        // kept: regeneration replaces the fixtures, nothing else.
        carry_over(out, &staging)?;
        std::fs::rename(out, &retired)?;
        std::fs::rename(&staging, out)?;
        std::fs::remove_dir_all(&retired)?;
    } else {
        generated.fixtures.write_to(out, &generated.reference)?;
    }
    print_summary(generated);
    Ok(())
}

/// Loads the committed JSON files under `out` for comparison.
fn read_committed(out: &Path) -> Result<infire_harness::fixtures::FixtureSet> {
    let mut set = infire_harness::fixtures::FixtureSet::new();
    fn visit(set: &mut infire_harness::fixtures::FixtureSet, dir: &Path, prefix: &str) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if path.is_dir() {
                visit(set, &path, &rel);
            } else if path.extension().is_some_and(|ext| ext == "json") {
                if let Ok(bytes) = std::fs::read(&path) {
                    let _ = set.add_bytes(&rel, bytes);
                }
            }
        }
    }
    visit(&mut set, out, "");
    if set.is_empty() {
        return Err(infire_harness::util::HarnessError(format!(
            "no fixtures found under {}",
            out.display()
        )));
    }
    Ok(set)
}

/// Copies the files under `from` that are not JSON fixtures into `to`.
fn carry_over(from: &Path, to: &Path) -> Result<()> {
    fn walk(from: &Path, to: &Path) -> Result<()> {
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let path = entry.path();
            let target = to.join(entry.file_name());
            if path.is_dir() {
                if !target.exists() {
                    std::fs::create_dir(&target)?;
                }
                walk(&path, &target)?;
            } else if path.extension().is_some_and(|ext| ext != "json") && !target.exists() {
                std::fs::copy(&path, &target)?;
            }
        }
        Ok(())
    }
    walk(from, to)
}

fn print_summary(generated: &infire_harness::Generated) {
    println!(
        "{} fixture files from reference {}",
        generated.fixtures.len(),
        generated.reference.commit()
    );
    for (path, bytes) in generated.fixtures.files() {
        println!("{:>10}  {path}", bytes.len());
    }
}
