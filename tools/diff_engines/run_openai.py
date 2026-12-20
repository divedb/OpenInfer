#!/usr/bin/env python3
"""Produces greedy or sampled runs from an SGLang or vLLM server.

Use the matching version from checkpoints.json. Each server receives the
token IDs in tests/qwen/<name>/prompts.json. Start it on the pinned revision
in bfloat16, for example:

  python -m sglang.launch_server --model-path DIR --dtype bfloat16 --port 30000
  vllm serve DIR --served-model-name default --dtype bfloat16 --port 30000

Read token IDs directly from SGLang's /generate response or vLLM's
/v1/completions logprobs. Sampled runs request one token per seed.

Usage:
  run_openai.py --url http://127.0.0.1:30000 --engine sglang --checkpoint NAME \\
      --mode greedy --max-new-tokens 64 --out greedy.json
"""

import argparse
import json
import pathlib
import urllib.request

import runs

ROOT = pathlib.Path(__file__).resolve().parents[2]


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def server_version(engine, url):
    path = "/server_info" if engine == "sglang" else "/version"
    with urllib.request.urlopen(url + path, timeout=30) as response:
        return json.load(response)["version"]


def generate(engine, url, model, ids, limit, **sampling):
    if engine == "sglang":
        if "seed" in sampling:
            sampling["sampling_seed"] = sampling.pop("seed")
        result = post(url + "/generate", {
            "input_ids": ids,
            "sampling_params": {"max_new_tokens": limit, **sampling},
        })
        reason = result["meta_info"]["finish_reason"]
        return result["output_ids"], reason["type"] if isinstance(reason, dict) else reason

    choice = post(url + "/v1/completions", {
        "model": model, "prompt": ids, "max_tokens": limit, "logprobs": 1,
        "return_tokens_as_token_ids": True, **sampling,
    })["choices"][0]
    tokens = choice["logprobs"]["tokens"]
    if any(not token.startswith("token_id:") for token in tokens):
        raise ValueError("vLLM did not return token IDs")
    return [int(token.removeprefix("token_id:")) for token in tokens], choice["finish_reason"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    parser.add_argument("--engine-version", help="explicit version for proxies without a version endpoint")
    parser.add_argument("--model", default="default", help="served model name")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("greedy", "sampled"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    meta = json.loads((ROOT / "tests/qwen" / args.checkpoint / "meta.json").read_text())
    prompts = runs.corpus_prompts(ROOT / "tests/qwen" / args.checkpoint / "prompts.json",
                                  set(args.cases) if args.cases else None)
    url = args.url.rstrip("/")
    version = args.engine_version or server_version(args.engine, url)
    runs.check_engine_version(args.engine, version)
    run = runs.new_run(args.engine, version, args.checkpoint,
                       meta["checkpoint"]["revision"], "bfloat16", args.mode)

    for name, ids in prompts:
        if args.mode == "greedy":
            generated, reason = generate(args.engine, url, args.model, ids,
                                         args.max_new_tokens, temperature=0)
            run["cases"].append({"name": name, "prompt_ids": ids,
                                 "generated_ids": generated, "finish_reason": reason})
            continue
        samples = []
        for seed in range(args.seeds):
            tokens, _ = generate(args.engine, url, args.model, ids, 1, seed=seed,
                                 temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
            if len(tokens) != 1:
                raise ValueError(f"{name}: expected one sampled token, got {len(tokens)}")
            samples.append(tokens[0])
        run["cases"].append({"name": name, "prompt_ids": ids, "temperature": args.temperature,
                             "top_k": args.top_k, "top_p": args.top_p, "samples": samples})
    runs.save(args.out, run)


if __name__ == "__main__":
    main()
