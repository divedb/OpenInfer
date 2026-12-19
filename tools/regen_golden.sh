#!/usr/bin/env bash
# Regenerates or checks tests/golden with reference/harness (roadmap M00-T02).
#
#   tools/regen_golden.sh                      regenerate tests/golden
#   tools/regen_golden.sh --check              fail unless tests/golden equals a regeneration
#   tools/regen_golden.sh --test               also run the harness self-tests
#   tools/regen_golden.sh --tokenizer NAME=PATH   add a real tokenizer.json to the fixtures
#   tools/regen_golden.sh --no-offline         let cargo fetch crates
#
# Model tokenizers: the harness picks up tokenizer.json for llama3_1_8b,
# llama4_scout and kimi_k2 from $INFIRE_MODELS_DIR or
# ~/.cache/openinfer/models/<name>/ (see tests/golden/README.md for the
# download commands); --tokenizer NAME=PATH adds or overrides one by hand.
# Without them the real-tokenizer fixtures are not regenerated and --check
# fails with download instructions.
#
# The reference tree in infire/ is the input and is never written to: the
# script refuses to run unless it is exactly the committed tree.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
reference="$repo/infire"
golden="$repo/tests/golden"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/openinfer/harness-target}"

mode=regenerate
self_test=0
cargo_flags=(--release --locked)
harness_flags=()
offline=1
while [ $# -gt 0 ]; do
    case "$1" in
        --check) mode=check ;;
        --test) self_test=1 ;;
        --no-offline) offline=0 ;;
        --tokenizer) harness_flags+=(--tokenizer "$2"); shift ;;
        -h | --help)
            sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "unknown argument: $1 (see --help)" >&2
            exit 2
            ;;
    esac
    shift
done
# Offline by default: every crate is pinned and already in the local registry.
if [ "$offline" = 1 ]; then
    cargo_flags+=(--offline)
fi

reference_status() {
    git -C "$reference" status --porcelain
}

if [ "$(reference_status)" != "?? TODO.md" ]; then
    echo "error: $reference has uncommitted changes; the fixtures must come from the committed tree" >&2
    reference_status >&2
    exit 1
fi
commit="$(git -C "$reference" rev-parse HEAD)"

cd "$repo/reference/harness"
# --locked: the pinned Cargo.lock is part of the harness, like the fixtures.
cargo build "${cargo_flags[@]}"
harness="$CARGO_TARGET_DIR/release/infire-harness"

if [ "$self_test" = 1 ]; then
    cargo test "${cargo_flags[@]}"
fi

if [ "$mode" = check ]; then
    "$harness" "${harness_flags[@]}" check --out "$golden"
else
    "$harness" "${harness_flags[@]}" all --out "$golden" --force
fi

if [ "$(reference_status)" != "?? TODO.md" ]; then
    echo "error: the run modified $reference" >&2
    reference_status >&2
    exit 1
fi
echo "golden fixtures: $mode, reference $commit"
