#!/usr/bin/env python3
"""Pins the Qwen checkpoints and generates their offline fixtures.

`fetch` downloads, for every checkpoint in `checkpoints.json`, the metadata
files of its pinned ModelScope revision (configs, tokenizer, chat template,
weight index) and the safetensors header of every shard, read with HTTP range
requests so no weights are downloaded. Every file is verified against the
SHA-256 ModelScope lists for that revision. The inputs land in
`$OPENINFER_MODELS_DIR/<name>/` (default `~/.cache/openinfer/models`).

`generate` turns those inputs into `tests/qwen/` without network access:
per checkpoint the verbatim `config.json`, `meta.json` (revision, digests,
shards, layer schedule, state dtypes and admissible topologies),
`inventory.json` (every tensor's dtype, shape, byte size and shard) and
`prompts.json` (the fixed corpus encoded and chat-rendered). `--check`
regenerates into a temporary directory and fails on any difference.

Usage:
  python3 tools/diff_engines/pin.py fetch [--only NAME ...]
  python3 tools/diff_engines/pin.py generate [--only NAME ...] [--check]
"""

import argparse
import filecmp
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import urllib.parse
import urllib.request

import fixtures

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECKPOINTS = pathlib.Path(__file__).resolve().parent / "checkpoints.json"
OUT_DIR = ROOT / "tests" / "qwen"
API = "https://www.modelscope.cn/api/v1/models"
RESOLVE = "https://www.modelscope.cn/models"

# Small files needed offline; any that a revision lacks is skipped.
METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
)


def models_dir():
    return pathlib.Path(
        os.environ.get("OPENINFER_MODELS_DIR",
                       pathlib.Path.home() / ".cache" / "openinfer" / "models"))


def load_checkpoints(only):
    entries = json.loads(CHECKPOINTS.read_text())["checkpoints"]
    if only:
        unknown = set(only) - {e["name"] for e in entries}
        if unknown:
            sys.exit(f"unknown checkpoint(s): {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["name"] in only]
    return entries


def http_get(url, byte_range=None):
    request = urllib.request.Request(url, headers={"User-Agent": "openinfer-pin"})
    if byte_range is not None:
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
        if byte_range is not None and response.status != 206:
            raise RuntimeError(f"{url}: range request answered {response.status}")
    return data


def file_url(ckpt, path):
    return (f"{RESOLVE}/{ckpt['modelscope']}/resolve/{ckpt['revision']}/"
            f"{urllib.parse.quote(path)}")


def list_files(ckpt):
    query = urllib.parse.urlencode({"Revision": ckpt["revision"], "Recursive": "true"})
    data = json.loads(http_get(f"{API}/{ckpt['modelscope']}/repo/files?{query}"))
    if not data.get("Success"):
        raise RuntimeError(f"{ckpt['modelscope']}: listing failed: {data.get('Message')}")
    return sorted(({"path": f["Path"], "bytes": f["Size"], "sha256": f["Sha256"]}
                   for f in data["Data"]["Files"] if f["Type"] == "blob"),
                  key=lambda f: f["path"])


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(ckpt):
    target = models_dir() / ckpt["name"]
    (target / "headers").mkdir(parents=True, exist_ok=True)
    files = list_files(ckpt)
    (target / "files.json").write_text(json.dumps(
        {"modelscope": ckpt["modelscope"], "revision": ckpt["revision"], "files": files},
        indent=2) + "\n")
    by_path = {f["path"]: f for f in files}

    for name in METADATA_FILES:
        entry = by_path.get(name)
        if entry is None:
            continue
        local = target / name
        if local.exists() and sha256(local.read_bytes()) == entry["sha256"]:
            continue
        data = http_get(file_url(ckpt, name))
        if sha256(data) != entry["sha256"]:
            raise RuntimeError(f"{ckpt['name']}/{name}: digest mismatch")
        local.write_bytes(data)

    for entry in files:
        if not entry["path"].endswith(".safetensors"):
            continue
        local = target / "headers" / (entry["path"] + ".header")
        if local.exists():
            continue
        url = file_url(ckpt, entry["path"])
        (length,) = struct.unpack("<Q", http_get(url, (0, 7)))
        if length + 8 > entry["bytes"]:
            raise RuntimeError(f"{entry['path']}: header length {length} exceeds file")
        # The 8-byte prefix is kept so that the file is a valid (truncated)
        # safetensors header block.
        local.write_bytes(struct.pack("<Q", length) + http_get(url, (8, 7 + length)))
    print(f"fetched {ckpt['name']} -> {target}")


def generate(entries, out_dir):
    corpus = json.loads((OUT_DIR / "corpus.json").read_text())
    for ckpt in entries:
        fixtures.write_checkpoint(ckpt, models_dir() / ckpt["name"],
                                  out_dir / ckpt["name"], corpus)


def compare_trees(expected, actual):
    diffs = []
    comparison = filecmp.dircmp(expected, actual)
    stack = [(comparison, pathlib.Path())]
    while stack:
        node, prefix = stack.pop()
        diffs += [str(prefix / f) for f in node.left_only + node.right_only + node.diff_files]
        diffs += [str(prefix / f) for f in node.funny_files]
        stack += [(sub, prefix / name) for name, sub in node.subdirs.items()]
    return sorted(diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("fetch", "generate"))
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--check", action="store_true",
                        help="generate into a temporary directory and compare")
    args = parser.parse_args()
    entries = load_checkpoints(args.only)

    if args.command == "fetch":
        for ckpt in entries:
            fetch(ckpt)
        return
    if not args.check:
        generate(entries, OUT_DIR)
        return
    with tempfile.TemporaryDirectory() as tmp:
        generate(entries, pathlib.Path(tmp))
        failures = []
        for ckpt in entries:
            committed = OUT_DIR / ckpt["name"]
            if not committed.is_dir():
                failures.append(f"{ckpt['name']}: not generated")
                continue
            failures += [f"{ckpt['name']}/{d}"
                         for d in compare_trees(committed, pathlib.Path(tmp) / ckpt["name"])]
    if failures:
        sys.exit("fixtures differ from a regeneration:\n  " + "\n  ".join(failures))
    print(f"{len(entries)} checkpoint fixture sets match a regeneration")


if __name__ == "__main__":
    main()
