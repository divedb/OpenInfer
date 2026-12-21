#!/usr/bin/env bash
# Rebuild the offline source archive from the tokenizer FFI lockfile.
# Pass --offline when all locked packages are already in the Cargo cache.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cargo vendor --manifest-path src/openinfer/tokenizer/ffi/Cargo.toml \
    --locked --versioned-dirs "$@" "$work/vendor" >/dev/null
# Use GNU tar and omit local mtimes, user IDs and gzip headers.
LC_ALL=C tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    --mode='u+rwX,go+rX,go-w' -C "$work/vendor" -cf - . \
    | gzip -n > "$work/tokenizer-crates.tar.gz"
mv "$work/tokenizer-crates.tar.gz" third_party/tokenizer-crates.tar.gz
