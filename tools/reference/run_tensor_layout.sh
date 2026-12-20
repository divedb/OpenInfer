#!/usr/bin/env bash
# Regenerates or checks tests/data/tensor_layout with the reference's
# tensor-layout tool, the oracle for apps/tensor_layout.cc.
#
#   tools/reference/run_tensor_layout.sh           regenerate
#   tools/reference/run_tensor_layout.sh --check   fail unless the files match
#
# The tool only builds together with infire-server (clap's `std` feature
# arrives through feature unification; docs/reference/BASELINE.md, section 6).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="$repo/tests/data/tensor_layout"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/openinfer/reference-target}"
check=0
[ "${1:-}" = --check ] && check=1

if [ "$(git -C "$repo/infire" status --porcelain)" != "?? TODO.md" ]; then
    echo "error: infire/ has uncommitted changes" >&2
    exit 1
fi
(cd "$repo/infire" && cargo build --release --locked --offline -q -p tensor-layout -p infire-server)
tool="$CARGO_TARGET_DIR/release/tensor-layout"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for bundle in llama3-mock-bundle llama4-mock-bundle nested-mock-bundle; do
    for mode in shape bytes mb; do
        "$tool" --output "$mode" "$repo/tests/data/$bundle" > "$tmp/$bundle.$mode.json"
    done
done
if [ "$check" = 1 ]; then
    diff -r "$out" "$tmp"
    echo "tests/data/tensor_layout matches the reference tool"
else
    mkdir -p "$out"
    cp "$tmp"/*.json "$out"/
    echo "wrote $(ls "$tmp" | wc -l) files to $out"
fi
