#!/usr/bin/env python3
"""Converts Kimi K2's tiktoken vocabulary into a HF `tokenizer.json`.

Kimi K2 ships `tiktoken.model` + `tokenization_kimi.py` (a tiktoken-backed
transformers tokenizer) and no `tokenizer.json`; the Rust reference (and the
C++ port) load `tokenizer.json` through the `tokenizers` crate. This script
performs that conversion:

  * vocab:  tiktoken mergeable ranks, byte sequences mapped through the GPT-2
            `bytes_to_unicode` table, id = rank; the 256 special ids are
            appended as added tokens (names from `tokenizer_config.json`'s
            `added_tokens_decoder`, `<|reserved_token_{i}|>` for the rest).
  * merges: every split of every token into two vocabulary tokens, ordered
            by the token's rank. tiktoken encodes a regex piece with the
            classic BPE loop whose merge priority is the rank of the
            concatenated pair, and it considers *any* adjacent pair whose
            concatenation is in the vocabulary — so the merge table must
            contain all such pairs, at that priority.
  * pre_tokenizer: `tokenization_kimi.py`'s `pat_str` as an `Isolated`
            `Split`, followed by `ByteLevel` (no prefix space, no regex).
  * decoder: `ByteLevel`.

All 256 added tokens are marked `special: true`, so the two
`encode_special_tokens` settings mirror tiktoken's `allowed_special="all"`
(extracted) and `disallowed_special=()` (not extracted). Unlike the official
transformers config — which leaves `<|tool_call_end|>` non-special — this
also makes `decode(skip_special_tokens=true)` skip it; that is the serving
behaviour the reference uses (`service.rs` decodes with skip=true).

Run with `--check <corpus.json>` to verify id equality against tiktoken on a
fixture corpus (from tests/golden/tokenizer/corpus.json).

Usage:
  python3 tools/convert_kimi_tiktoken.py \
      --tiktoken ~/.cache/openinfer/models/kimi_k2/tiktoken.model \
      --config  ~/.cache/openinfer/models/kimi_k2/tokenizer_config.json \
      --out     ~/.cache/openinfer/models/kimi_k2/tokenizer.json \
      [--check tests/golden/tokenizer/corpus.json]
"""

import argparse
import json


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 reversible byte <-> unicode-character table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


# tokenization_kimi.py::TikTokenTokenizer.pat_str
PAT_STR = "|".join(
    [
        r"[\p{Han}]+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


def load_tiktoken_bpe(path: str) -> dict[bytes, int]:
    """`tiktoken.load.load_tiktoken_bpe` without importing tiktoken.

    Lines are `<base64 token> <rank>`; a `#version:` header is skipped.
    """
    import base64

    ranks = {}
    for line in open(path, "rb").read().split(b"\n"):
        if not line or line.startswith(b"#version:"):
            continue
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)
    return ranks


def all_split_merges(vocab: dict[str, int]) -> list[tuple[str, str]]:
    """Every (left, right) pair whose concatenation is a vocab token, in rank
    order — exactly the candidates tiktoken's byte-pair merge considers, at
    exactly its priorities."""
    merges: list[tuple[str, str]] = []
    unsplittable = 0
    for token, _rank in sorted(vocab.items(), key=lambda kv: kv[1]):
        for k in range(1, len(token)):
            left, right = token[:k], token[k:]
            if left in vocab and right in vocab:
                merges.append((left, right))
        if len(token) > 1:
            unsplittable += 1
    if not merges:
        raise SystemExit("no merge pairs found")
    return merges


def convert(tiktoken_path: str, config_path: str) -> dict:
    ranks = load_tiktoken_bpe(tiktoken_path)
    if len(set(ranks.values())) != len(ranks):
        raise SystemExit("duplicate ranks in tiktoken.model")
    byte_map = bytes_to_unicode()
    vocab = {
        "".join(byte_map[b] for b in token): rank for token, rank in ranks.items()
    }
    if len(vocab) != len(ranks):
        raise SystemExit("byte->unicode mapping collided; vocabulary is not injective")
    for byte, char in byte_map.items():
        if char not in vocab:
            raise SystemExit(f"byte {byte:#x} has no token; byte-level encoding impossible")

    num_base = len(ranks)
    special_ids = range(num_base, num_base + 256)
    config = json.load(open(config_path))
    named = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    added = []
    for i in special_ids:
        content = named.get(i, f"<|reserved_token_{i}|>")
        added.append(
            {
                "id": i,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    merges = all_split_merges(vocab)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": PAT_STR},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subunit_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [list(pair) for pair in merges],
        },
    }


def check(tokenizer_json: str, tiktoken_path: str, config_path: str, corpus_path: str) -> int:
    import tiktoken
    from tokenizers import Tokenizer

    config = json.load(open(config_path))
    named = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(tiktoken_path)
    num_base = len(ranks)
    special = {
        (named.get(i, f"<|reserved_token_{i}|>")): i
        for i in range(num_base, num_base + 256)
    }
    model = tiktoken.Encoding(
        name="kimi-check",
        pat_str=PAT_STR,
        mergeable_ranks=ranks,
        special_tokens=special,
    )

    bundle = Tokenizer.from_file(tokenizer_json)
    bundle.encode_special_tokens = False  # extraction on  == allowed_special="all"
    raw = Tokenizer.from_file(tokenizer_json)
    raw.encode_special_tokens = True  # extraction off == disallowed_special=()

    texts = [t["text"] for t in json.load(open(corpus_path))["texts"]]
    mismatches = 0
    for text in texts:
        expected_all = model.encode(text, allowed_special="all")
        expected_none = model.encode(text, disallowed_special=())
        got_all = bundle.encode(text, add_special_tokens=False).ids
        got_none = raw.encode(text, add_special_tokens=False).ids
        for label, expected, got in (
            ("all", expected_all, got_all),
            ("none", expected_none, got_none),
        ):
            if expected != got:
                mismatches += 1
                if mismatches <= 5:
                    first = next(
                        (i for i, (a, b) in enumerate(zip(expected, got)) if a != b),
                        min(len(expected), len(got)),
                    )
                    print(
                        f"MISMATCH[{label}] len {len(expected)} vs {len(got)} at {first}: "
                        f"{expected[first:first+8]} vs {got[first:first+8]} text={text[:60]!r}"
                    )
    print(f"{len(texts)} texts x 2 settings: {mismatches} mismatches")
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiktoken", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", help="corpus.json for the tiktoken equality check")
    args = parser.parse_args()

    tokenizer = convert(args.tiktoken, args.config)
    with open(args.out, "w") as f:
        json.dump(tokenizer, f, ensure_ascii=False)
    vocab_size = len(tokenizer["model"]["vocab"])
    print(
        f"wrote {args.out}: {vocab_size} model tokens, "
        f"{len(tokenizer['added_tokens'])} added tokens, "
        f"{len(tokenizer['model']['merges'])} merges"
    )
    if args.check:
        raise SystemExit(1 if check(args.out, args.tiktoken, args.config, args.check) else 0)


if __name__ == "__main__":
    main()
