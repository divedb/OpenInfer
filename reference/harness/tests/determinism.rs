//! Harness self-tests (roadmap M00-T02): regenerating every fixture must give
//! the same bytes, on this machine and on any other, and the code the harness
//! copies from the reference must still match it.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use infire_harness::fixtures::FixtureSet;
use infire_harness::Generated;

/// Generation is single-threaded by design: two generators set reference
/// environment variables (`INFIRE_KV_ADMISSION`, the Kimi FP8 flag) while the
/// reference reads them. The test threads therefore take turns.
static GENERATION: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    GENERATION.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Runs every generator; the caller holds `lock()`.
fn generate_all() -> Generated {
    let reference = infire_harness::util::default_reference_dir();
    let repo_root = infire_harness::util::repo_root(&reference);
    let tokenizers = infire_harness::util::model_tokenizers();
    infire_harness::generate(&reference, &repo_root, tokenizers, &[]).expect("generation")
}

fn manifest(generated: &Generated) -> String {
    generated
        .fixtures
        .manifest(&generated.reference)
        .to_pretty()
}

#[test]
fn regenerating_gives_identical_bytes() {
    let _lock = lock();
    let first = generate_all();
    let second = generate_all();
    assert!(
        first.fixtures.len() >= 60,
        "only {} fixture files",
        first.fixtures.len()
    );
    let diff = first.fixtures.diff(&second.fixtures);
    let paths: Vec<&str> = diff.iter().map(|(path, _, _)| path.as_str()).collect();
    assert!(diff.is_empty(), "files that changed between two runs: {paths:?}");
    assert_eq!(manifest(&first), manifest(&second));

    // Every generator must have contributed.
    for family in [
        "rng/",
        "config/",
        "kv_pages/",
        "rope/",
        "chat/",
        "tokenizer/",
        "schema/",
        "batch_traces/",
        "kernel_launch/",
    ] {
        assert!(
            first.fixtures.files().keys().any(|path| path.starts_with(family)),
            "no fixture under {family}"
        );
    }
}

#[test]
fn fixtures_are_self_contained_json() {
    let _lock = lock();
    let generated = generate_all();
    // Only specific paths: short generic ones like /tmp legitimately occur
    // inside real tokenizer vocabularies (Kimi has a literal "/tmp" token).
    let mut machine_strings: Vec<String> = vec![env!("CARGO_MANIFEST_DIR").to_string()];
    if let Some(home) = std::env::var_os("HOME") {
        machine_strings.push(home.to_string_lossy().to_string());
    }
    if let Ok(cwd) = std::env::current_dir() {
        machine_strings.push(cwd.display().to_string());
    }
    for (path, bytes) in generated.fixtures.files() {
        assert_eq!(bytes.last(), Some(&b'\n'), "{path}: no trailing newline");
        let text = String::from_utf8(bytes.clone()).expect("{path}: UTF-8");
        serde_json::from_str::<serde_json::Value>(&text)
            .unwrap_or_else(|err| panic!("{path}: not JSON: {err}"));
        for needle in &machine_strings {
            assert!(
                !needle.is_empty() && !text.contains(needle.as_str()),
                "{path} contains the machine path {needle:?}"
            );
        }
    }
}

#[test]
fn manifest_pins_the_reference_and_lists_every_file() {
    let _lock = lock();
    let generated = generate_all();
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest(&generated)).expect("manifest is JSON");
    assert_eq!(manifest["fixture_schema"], "infire.golden/1");
    let commit = manifest["reference"]["commit"].as_str().unwrap();
    assert_eq!(commit.len(), 40, "reference commit {commit}");
    assert!(commit.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        manifest["reference"]["tree"],
        "clean except untracked `TODO.md`"
    );
    assert!(manifest["toolchain"]["rustc"].as_str().is_some());
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), generated.fixtures.len());
    assert_eq!(manifest["file_count"], files.len());
    for entry in files {
        let path = entry["path"].as_str().unwrap();
        let bytes = &generated.fixtures.files()[path];
        assert_eq!(entry["bytes"].as_u64().unwrap() as usize, bytes.len());
        assert_eq!(entry["sha256"], sha256(bytes));
    }
    // Gaps in the coverage are recorded, never hidden: the pending list is
    // empty exactly when all three model tokenizers have been downloaded.
    let downloaded = infire_harness::util::model_tokenizers().len();
    let pending = manifest["pending"].as_array().unwrap();
    assert_eq!(pending.is_empty(), downloaded == 3, "pending: {pending:?}");
}

#[test]
fn verbatim_copies_match_the_reference() {
    let reference = infire_harness::util::default_reference_dir();
    infire_harness::reference::verify(&reference).expect("copies differ from the reference");
}

#[test]
fn launch_copies_match_the_reference() {
    // The kernel launch table compares its copies and its evidence anchors on
    // every run; a failure there fails the generation.
    let _lock = lock();
    let reference = infire_harness::util::default_reference_dir();
    let repo_root = infire_harness::util::repo_root(&reference);
    infire_harness::generate(&reference, &repo_root, Vec::new(), &["kernel-launch-table"])
        .expect("kernel launch table");
}

#[test]
fn json_emitter_keeps_key_order_and_float_bits() {
    use infire_harness::json::J;
    let value = J::Obj(vec![
        ("z".to_string(), J::F32(0.1)),
        ("a".to_string(), J::Arr(vec![1u32.into(), 2u32.into()])),
        ("z".to_string(), J::str("twice")),
        ("empty".to_string(), J::empty_obj()),
    ]);
    let text = value.to_pretty();
    assert_eq!(
        text,
        "{\n  \"z\": {\"bits\": \"0x3dcccccd\", \"value\": 0.1},\n  \"a\": [1, 2],\n  \"z\": \"twice\",\n  \"empty\": {}\n}\n"
    );
    assert_eq!(text, value.clone().to_pretty());
}

#[test]
fn fixture_sets_never_write_the_same_file_twice() {
    let mut set = FixtureSet::new();
    set.add_bytes("a.json", b"{}".to_vec()).unwrap();
    assert!(set.add_bytes("a.json", b"{}".to_vec()).is_err());
    let mut other = FixtureSet::new();
    other.add_bytes("a.json", b"[]".to_vec()).unwrap();
    other.add_bytes("b.json", b"{}".to_vec()).unwrap();
    let diff = set.diff(&other);
    assert_eq!(
        diff.iter().map(|(path, _, _)| path.as_str()).collect::<Vec<_>>(),
        vec!["a.json", "b.json"]
    );
    assert_eq!(diff[0].1.as_deref(), Some(&b"{}"[..]));
    assert_eq!(diff[1].2.as_deref(), Some(&b"{}"[..]));
}

#[test]
fn write_to_refuses_a_non_empty_directory() {
    let _lock = lock();
    let generated = generate_all();
    let dir = std::env::temp_dir().join(format!("infire-harness-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keep.txt"), "keep").unwrap();
    assert!(generated.fixtures.write_to(&dir, &generated.reference).is_err());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn committed_fixtures_match_a_regeneration() {
    // Runs only when the repository's fixtures are present next to the
    // harness, which is the layout `tools/regen_golden.sh --check` relies on.
    let reference = infire_harness::util::default_reference_dir();
    let committed: PathBuf = infire_harness::util::repo_root(&reference).join("tests/golden");
    if !committed.join("manifest.json").exists() {
        eprintln!("skipped: {} has no fixtures", committed.display());
        return;
    }
    let _lock = lock();
    let generated = generate_all();
    let mut fresh = FixtureSet::new();
    for (path, bytes) in generated.fixtures.files() {
        fresh.add_bytes(path, bytes.clone()).unwrap();
    }
    fresh
        .add_bytes("manifest.json", manifest(&generated).into_bytes())
        .unwrap();
    let mut on_disk = FixtureSet::new();
    fn visit(set: &mut FixtureSet, dir: &Path, prefix: &str) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if path.is_dir() {
                visit(set, &path, &rel);
            } else if path.extension().is_some_and(|ext| ext == "json") {
                set.add_bytes(&rel, std::fs::read(&path).unwrap()).ok();
            }
        }
    }
    visit(&mut on_disk, &committed, "");
    let diff = on_disk.diff(&fresh);
    let paths: Vec<&str> = diff.iter().map(|(path, _, _)| path.as_str()).collect();
    assert!(diff.is_empty(), "tests/golden is stale; run tools/regen_golden.sh: {paths:?}");
}
