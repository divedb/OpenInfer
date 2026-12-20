"""Builds the offline Qwen fixture set of one pinned checkpoint.

The functions here read only local inputs (see pin.py) and write
deterministic JSON: keys in insertion order, two-space indentation, a
trailing newline. Every derived value is computed from the pinned files by
rules written out in this module, independently of the C++ code it checks.
"""

import hashlib
import json
import math
import pathlib
import struct

import chat_render

SCHEMA_PREFIX = "openinfer.qwen"

# Bytes per element of the safetensors dtypes that occur in the checkpoints.
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I32": 4, "U8": 1,
               "U32": 4, "I64": 8, "U64": 8}

# Candidate parallel sizes. A pair is admissible when every sharded dimension
# divides evenly (see admissible_topologies); memory fit is not considered.
TP_CANDIDATES = (1, 2, 4, 8)
PP_CANDIDATES = (1, 2, 4)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def text_config(config):
    return config.get("text_config", config)


def read_headers(source):
    """Returns {shard: (header_sha256, {tensor: entry})} for every header."""
    shards = {}
    for path in sorted((source / "headers").glob("*.header")):
        data = path.read_bytes()
        (length,) = struct.unpack("<Q", data[:8])
        header = json.loads(data[8:8 + length])
        header.pop("__metadata__", None)
        shards[path.name.removesuffix(".header")] = (sha256(data[8:8 + length]), header)
    return shards


def build_inventory(source, files):
    shards = read_headers(source)
    sizes = {f["path"]: f["bytes"] for f in files}
    index = json.loads((source / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    tensors = []
    shard_rows = []
    for shard, (digest, header) in shards.items():
        data_bytes = 0
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            elements = math.prod(entry["shape"])
            if end - begin != elements * DTYPE_BYTES[entry["dtype"]]:
                raise ValueError(f"{shard}/{name}: byte range disagrees with dtype and shape")
            if weight_map.get(name) != shard:
                raise ValueError(f"{name}: index maps it to {weight_map.get(name)}, header to {shard}")
            data_bytes = max(data_bytes, end)
            tensors.append({"name": name, "dtype": entry["dtype"], "shape": entry["shape"],
                            "bytes": end - begin, "shard": shard})
        (length,) = struct.unpack("<Q", (source / "headers" / (shard + ".header")).read_bytes()[:8])
        if 8 + length + data_bytes != sizes[shard]:
            raise ValueError(f"{shard}: header + data != file size")
        shard_rows.append({"file": shard, "bytes": sizes[shard], "header_bytes": length,
                           "header_sha256": digest, "tensors": len(header)})
    if len(tensors) != len(weight_map):
        raise ValueError("index and headers list different tensor sets")
    tensors.sort(key=lambda t: t["name"])
    return tensors, shard_rows


def layer_schedule(config):
    """Mixer and FFN kind of every decoder layer, from the HF config rules."""
    text = text_config(config)
    layers = text["num_hidden_layers"]
    mlp_only = set(text.get("mlp_only_layers") or [])
    model_type = text["model_type"]
    if "layer_types" in text:
        mixers = list(text["layer_types"])
    else:
        mixers = ["full_attention"] * layers
    if model_type == "qwen3":
        ffns = ["dense"] * layers
    elif model_type == "qwen3_moe":
        step = text.get("decoder_sparse_step", 1)
        ffns = ["moe" if text["num_experts"] > 0 and i not in mlp_only and (i + 1) % step == 0
                else "dense" for i in range(layers)]
    else:
        ffns = ["dense" if i in mlp_only else "moe" for i in range(layers)]
    return mixers, ffns


def state_profile(config):
    text = text_config(config)
    mixers, _ = layer_schedule(config)
    dtype = text.get("torch_dtype", text.get("dtype"))
    profile = {"kv_cache": {
        "dtype": dtype,
        "layers": mixers.count("full_attention"),
        "kv_heads": text["num_key_value_heads"],
        "head_dim": text.get("head_dim", text["hidden_size"] // text["num_attention_heads"]),
    }}
    if "linear_attention" in mixers:
        key_dim = text["linear_num_key_heads"] * text["linear_key_head_dim"]
        value_dim = text["linear_num_value_heads"] * text["linear_value_head_dim"]
        profile["conv_state"] = {
            "dtype": dtype,
            "layers": mixers.count("linear_attention"),
            "channels": 2 * key_dim + value_dim,
            "history": text["linear_conv_kernel_dim"] - 1,
        }
        profile["recurrent_state"] = {
            "dtype": text["mamba_ssm_dtype"],
            "layers": mixers.count("linear_attention"),
            "heads": text["linear_num_value_heads"],
            "key_head_dim": text["linear_key_head_dim"],
            "value_head_dim": text["linear_value_head_dim"],
        }
    return profile


def admissible_topologies(config):
    """TP/PP pairs whose sharded dimensions divide evenly.

    Query heads, the gated attention projections, linear-attention key and
    value heads and every FFN width shard by TP. Key/value heads either shard
    (TP divides them) or replicate (they divide TP). PP partitions layers as
    the reference does, `rchunks(ceil(L / pp))` with the short chunk first,
    which must yield exactly `pp` stages.
    """
    text = text_config(config)
    widths = [text.get("intermediate_size"), text.get("moe_intermediate_size"),
              text.get("shared_expert_intermediate_size")]
    heads = [text["num_attention_heads"], text.get("linear_num_key_heads"),
             text.get("linear_num_value_heads")]
    kv = text["num_key_value_heads"]
    pairs = []
    for tp in TP_CANDIDATES:
        if any(v is not None and v % tp for v in heads + widths):
            continue
        if kv % tp and tp % kv:
            continue
        layers = text["num_hidden_layers"]
        for pp in PP_CANDIDATES:
            chunk = -(-layers // pp)
            if -(-layers // chunk) == pp:
                pairs.append({"tp": tp, "pp": pp, "kv_heads_per_rank": max(1, kv // tp)})
    return pairs


def template_sources(source):
    found = {}
    jinja = source / "chat_template.jinja"
    if jinja.exists():
        found["chat_template.jinja"] = jinja.read_text()
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    if isinstance(tokenizer_config.get("chat_template"), str):
        found["tokenizer_config.json"] = tokenizer_config["chat_template"]
    return found


def effective_template(sources):
    # chat_template.jinja wins over tokenizer_config.json, as in the C++ bundle.
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        if name in sources:
            return name, sources[name]
    raise ValueError("no chat template")


def build_meta(ckpt, source, config, files, tensors, shard_rows):
    text = text_config(config)
    by_path = {f["path"]: f for f in files}
    mixers, ffns = layer_schedule(config)
    sources = template_sources(source)
    template_name, template = effective_template(sources)
    generation = json.loads((source / "generation_config.json").read_text())
    dtypes = {}
    for t in tensors:
        dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
    return {
        "schema": f"{SCHEMA_PREFIX}.meta/1",
        "semantics": {
            "files": "SHA-256 and size of each pinned metadata file, as ModelScope lists them for the revision and as verified on download.",
            "shards": "Every *.safetensors file of the revision: size, header length and the SHA-256 of the header JSON bytes, read by range request.",
            "chat_template": "`effective` is the template a bundle uses (chat_template.jinja before tokenizer_config.json); `sources` lists every place one was found.",
            "layers": "Per-layer mixer and FFN kind derived from the HF config rules for the model type.",
            "state": "Per-sequence state the runtime must budget: paged KV for full attention, convolution history and recurrent state for linear attention.",
            "topologies": "TP/PP pairs whose sharded dimensions divide evenly; admissible, not validated on hardware.",
        },
        "checkpoint": {k: ckpt[k] for k in ("name", "modelscope", "huggingface", "revision", "milestone")},
        "files": {name: {"bytes": by_path[name]["bytes"], "sha256": by_path[name]["sha256"]}
                  for name in sorted(by_path) if (source / name).exists()},
        "model": {
            "architectures": config.get("architectures"),
            "model_type": config["model_type"],
            "text_model_type": text["model_type"],
            "dtype": text.get("torch_dtype", text.get("dtype")),
            "tensor_dtypes": dict(sorted(dtypes.items())),
            "tensors": len(tensors),
            "text_tensors": sum(1 for t in tensors if not t["name"].startswith(("model.visual.", "mtp."))),
            "weight_bytes": sum(t["bytes"] for t in tensors),
            "tie_word_embeddings": text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)),
        },
        "shards": shard_rows,
        "chat_template": {
            "effective": template_name,
            "sha256": sha256(template.encode()),
            "sources": {name: sha256(t.encode()) for name, t in sources.items()},
        },
        "generation_config": generation,
        "layers": {"mixers": mixers, "ffns": ffns},
        "state": state_profile(config),
        "topologies": admissible_topologies(config),
    }


def build_prompts(source, corpus):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    _, template = effective_template(template_sources(source))

    def encode(text, encode_special_tokens):
        tokenizer.encode_special_tokens = encode_special_tokens
        return tokenizer.encode(text, add_special_tokens=False).ids

    raw = [{"name": c["name"], "text": c["text"],
            "ids": encode(c["text"], False),
            "ids_special_as_text": encode(c["text"], True)} for c in corpus["texts"]]
    chats = []
    for c in corpus["chats"]:
        rendered = chat_render.render(template, c["messages"], tools=c.get("tools"),
                                      **c.get("kwargs", {}))
        chats.append({"name": c["name"], "rendered": rendered, "ids": encode(rendered, False)})
    names = {row["name"] for row in raw if row["ids"]}
    names.update("chat:" + row["name"] for row in chats)
    suffixes = corpus["continuations"]
    if names != suffixes.keys():
        raise ValueError(f"continuation coverage differs: {sorted(names ^ suffixes.keys())}")
    continuations = {name: encode(text, False) for name, text in suffixes.items()}
    if not all(continuations.values()):
        raise ValueError("empty teacher-forced continuation")
    return {
        "schema": f"{SCHEMA_PREFIX}.prompts/1",
        "semantics": {
            "ids": "tokenizers 0.21.2 (the reference's pinned crate version) on the pinned tokenizer.json, add_special_tokens=false, special tokens matched (encode_special_tokens=false) as for prompts in the reference.",
            "ids_special_as_text": "The same with encode_special_tokens=true, the setting of the reference's decode-side tokenizer.",
            "rendered": "The effective chat template rendered with transformers' Jinja environment (see tools/diff_engines/chat_render.py), add_generation_prompt=true.",
        },
        "tokenizer_sha256": sha256((source / "tokenizer.json").read_bytes()),
        "texts": raw,
        "chats": chats,
        "continuation_ids": continuations,
    }


def write_inventory(path, tensors):
    """Writes the inventory with one tensor per line, to keep it diffable."""
    head = json.dumps({
        "schema": f"{SCHEMA_PREFIX}.inventory/1",
        "semantics": "Every tensor of the checkpoint sorted by name as [name, safetensors dtype, shape, byte size, shard file], from the shard headers.",
    }, indent=2)[:-2]
    rows = ",\n".join("    " + json.dumps([t["name"], t["dtype"], t["shape"], t["bytes"], t["shard"]],
                                           separators=(",", ":"))
                      for t in tensors)
    path.write_text(f'{head},\n  "tensors": [\n{rows}\n  ]\n}}\n')


def write_checkpoint(ckpt, source, out, corpus):
    files = json.loads((source / "files.json").read_text())
    if files["revision"] != ckpt["revision"]:
        raise ValueError(f"{source}: fetched revision {files['revision']}, pinned {ckpt['revision']}")
    files = files["files"]
    config_bytes = (source / "config.json").read_bytes()
    config = json.loads(config_bytes)
    tensors, shard_rows = build_inventory(source, files)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_bytes(config_bytes)
    dump(out / "meta.json", build_meta(ckpt, source, config, files, tensors, shard_rows))
    write_inventory(out / "inventory.json", tensors)
    dump(out / "prompts.json", build_prompts(source, corpus))
