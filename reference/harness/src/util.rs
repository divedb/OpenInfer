//! Shared helpers: errors, hex, hashing and deterministic PRNG construction.

use std::fmt;
use std::path::{Path, PathBuf};

/// Every harness failure is reported as one message; the harness is a CLI tool.
#[derive(Debug)]
pub struct HarnessError(pub String);

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for HarnessError {}

impl From<String> for HarnessError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<std::io::Error> for HarnessError {
    fn from(err: std::io::Error) -> Self {
        Self(format!("io error: {err}"))
    }
}

pub type Result<T> = std::result::Result<T, HarnessError>;

/// Reads a file relative to the reference root and returns it as UTF-8 text.
pub fn read_reference_text(reference: &Path, relative: &str) -> Result<String> {
    let bytes = read_reference(reference, relative)?;
    String::from_utf8(bytes).map_err(|err| HarnessError(format!("{relative}: {err}")))
}

#[macro_export]
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::util::HarnessError(format!($($arg)*)))
    };
}

/// Fails with `message` when `cond` is false. Harness `ensure!` calls guard the
/// assumptions a fixture relies on; a failing check means the fixture would be
/// wrong, never that the reference misbehaved.
#[macro_export]
macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            $crate::bail!($($arg)*);
        }
    };
}

pub const HEX: &[u8; 16] = b"0123456789abcdef";

/// Lowercase hex of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// `words` as lowercase hex, 8 digits per word, most significant digit first.
pub fn hex_u32s(words: &[u32]) -> String {
    let mut out = String::with_capacity(words.len() * 8);
    for &w in words {
        out.push_str(&format!("{w:08x}"));
    }
    out
}

/// `values` as lowercase hex, 16 digits per value.
pub fn hex_u64s(values: &[u64]) -> String {
    let mut out = String::with_capacity(values.len() * 16);
    for &v in values {
        out.push_str(&format!("{v:016x}"));
    }
    out
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    hex(digest.as_ref())
}

/// Reads a file relative to the reference root and returns `(relative_path, bytes)`.
pub fn read_reference(reference: &Path, relative: &str) -> Result<Vec<u8>> {
    Ok(std::fs::read(reference.join(relative))?)
}

/// Root of the frozen reference checkout (`<repo>/infire`).
pub fn default_reference_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../infire");
    std::fs::canonicalize(&dir).unwrap_or_else(|_| dir)
}

/// Repository root that contains both `infire/` and `reference/`.
pub fn repo_root(reference: &Path) -> PathBuf {
    reference
        .parent()
        .and_then(Path::parent)
        .unwrap_or(reference)
        .to_path_buf()
}

/// Model tokenizer files the fixtures are generated from when they have been
/// downloaded (roadmap Q-05): `tokenizer.json` under
/// `$INFIRE_MODELS_DIR/<name>/` (default `~/.cache/openinfer/models/<name>/`)
/// for `llama3_1_8b`, `llama4_scout` and `kimi_k2`. Kimi K2 ships no HF
/// `tokenizer.json`; its file is produced by `tools/convert_kimi_tiktoken.py`.
pub fn model_tokenizers() -> Vec<(String, PathBuf)> {
    const NAMES: [&str; 3] = ["llama3_1_8b", "llama4_scout", "kimi_k2"];
    let root = std::env::var_os("INFIRE_MODELS_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                Path::new(&home).join(".cache").join("openinfer").join("models")
            })
        });
    let Some(root) = root else {
        return Vec::new();
    };
    NAMES
        .iter()
        .filter_map(|name| {
            let path = root.join(name).join("tokenizer.json");
            path.is_file().then(|| (name.to_string(), path))
        })
        .collect()
}

/// Deterministic PRNG for corpora and scenario construction. The reference
/// uses `ChaCha20Rng` for the same purpose (`seed_from_u64`), so corpora can be
/// rebuilt exactly on any platform with the same `rand` crates.
pub fn corpus_rng(seed: u64) -> rand_chacha::ChaCha20Rng {
    rand::SeedableRng::seed_from_u64(seed)
}
