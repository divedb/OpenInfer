//! Identity of the reference the fixtures were generated from.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::J;
use crate::util::{read_reference, sha256_hex, Result};

/// The only `git status --porcelain` line the frozen reference may show
/// (`docs/reference/BASELINE.md`, M00-T01).
const ALLOWED_UNTRACKED: &str = "?? TODO.md";

/// Crate versions that decide fixture bytes. They come from the harness
/// `Cargo.lock`, which was seeded from the reference lock so every shared crate
/// resolves to the reference's version.
const VERSIONED_CRATES: &[&str] = &[
    "rand",
    "rand_chacha",
    "rand_core",
    "tokenizers",
    "onig",
    "minijinja",
    "serde_json",
    "chrono",
    "fixedbitset",
    "half",
    "safetensors",
    "memmap2",
];

pub struct ReferenceMeta {
    /// Repository root that contains `infire/` and `reference/`.
    pub repo_root: PathBuf,
    /// The frozen reference checkout.
    pub reference_dir: PathBuf,
    commit: String,
    tree_status: String,
    cargo_lock_sha256: String,
    rustc: String,
    crate_versions: Vec<(String, String)>,
}

impl ReferenceMeta {
    /// Collects the identity with git and rustc. Fails when the reference tree
    /// differs from its commit, because fixtures from a modified reference do
    /// not describe the frozen baseline.
    pub fn collect(reference_dir: &Path, repo_root: &Path) -> Result<Self> {
        let git = |args: &[&str]| -> Result<String> {
            let out = Command::new("git")
                .args(args)
                .current_dir(reference_dir)
                .output()?;
            if !out.status.success() {
                return Err(crate::util::HarnessError(format!(
                    "git {} failed: {}",
                    args.join(" "),
                    String::from_utf8_lossy(&out.stderr).trim()
                )));
            }
            Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
        };
        let commit = git(&["rev-parse", "HEAD"])?;
        let status = git(&["status", "--porcelain"])?;
        let clean = status.is_empty() || status == ALLOWED_UNTRACKED;
        if !clean {
            return Err(crate::util::HarnessError(format!(
                "reference tree is modified; `git -C {} status --porcelain` prints:\n{status}",
                reference_dir.display()
            )));
        }
        let rustc = Command::new("rustc")
            .arg("--version")
            .output()
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        let lock = read_reference(reference_dir, "Cargo.lock")?;
        let harness_lock = include_str!("../Cargo.lock").to_string();
        let mut crate_versions = Vec::new();
        for name in VERSIONED_CRATES {
            let version = lock_version(&harness_lock, name)
                .ok_or_else(|| crate::util::HarnessError(format!("{name} missing from Cargo.lock")))?;
            crate_versions.push((name.to_string(), version));
        }
        Ok(Self {
            repo_root: repo_root.to_path_buf(),
            reference_dir: reference_dir.to_path_buf(),
            commit,
            tree_status: if status.is_empty() {
                "clean".to_string()
            } else {
                format!("clean except untracked `TODO.md`")
            },
            cargo_lock_sha256: sha256_hex(&lock),
            rustc,
            crate_versions,
        })
    }

    pub fn commit(&self) -> &str {
        &self.commit
    }

    pub fn to_json(&self) -> J {
        J::obj(vec![
            ("path".into(), J::str("infire")),
            ("commit".into(), J::str(&self.commit)),
            ("tree".into(), J::str(&self.tree_status)),
            (
                "cargo_lock_sha256".into(),
                J::str(&self.cargo_lock_sha256),
            ),
        ])
    }

    pub fn toolchain_json(&self) -> J {
        J::obj(vec![
            ("rustc".into(), J::str(&self.rustc)),
            (
                "crates".into(),
                J::Obj(
                    self.crate_versions
                        .iter()
                        .map(|(name, version)| (name.clone(), J::str(version)))
                        .collect(),
                ),
            ),
        ])
    }
}

/// `version = "…"` of `name` in a Cargo.lock text.
fn lock_version(lock: &str, name: &str) -> Option<String> {
    let header = format!("name = \"{name}\"\n");
    let start = lock.find(&header)?;
    let rest = &lock[start + header.len()..];
    let line = rest.lines().find(|l| l.starts_with("version = "))?;
    let value = line.trim_start_matches("version = ");
    Some(value.trim_matches('"').to_string())
}
