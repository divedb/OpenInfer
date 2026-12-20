#!/usr/bin/env python3
"""Produces teacher-forced, greedy or sampled runs with Hugging Face Transformers.

Transformers is the numerical oracle for teacher-forced logits. The model is
loaded from a local directory holding the pinned revision (for example a
`modelscope download --revision <commit>` of the checkpoint) in bfloat16, and
every prompt comes from the checkpoint's tests/qwen/<name>/prompts.json, so
all engines see identical token ids.

Teacher-forced mode uses the fixed continuations in prompts.json. Supply
--continuations to replay a greedy run for the same revision and prompts.
Use the Transformers version in checkpoints.json with torch and accelerate.

Usage:
  run_transformers.py --model-dir DIR --checkpoint NAME --mode greedy \\
      --max-new-tokens 64 --out greedy.json
  run_transformers.py --model-dir DIR --checkpoint NAME --mode teacher_forced \\
      --top-k 20 --out tf.json
  run_transformers.py --model-dir DIR --checkpoint NAME --mode sampled \\
      --seeds 2000 --temperature 0.7 --top-k 20 --top-p 0.95 --out sampled.json
"""

import argparse
import json
import pathlib

import runs

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_model(model_dir):
    import torch
    import transformers

    runs.check_engine_version("transformers", transformers.__version__)
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto"}
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    except ValueError:
        model = transformers.AutoModelForImageTextToText.from_pretrained(model_dir, **kwargs)
    model.eval()
    return model, transformers.__version__


def eos_ids(model_dir):
    ids = set()
    for name in ("config.json", "generation_config.json"):
        path = pathlib.Path(model_dir) / name
        if path.exists():
            data = json.loads(path.read_text())
            value = data.get("text_config", data).get("eos_token_id", data.get("eos_token_id"))
            ids.update(value if isinstance(value, list) else [value] if value is not None else [])
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=runs.MODES, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", nargs="*", help="restrict to these corpus names")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--continuations", help="greedy run supplying teacher-forced ids")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    import torch

    meta = json.loads((ROOT / "tests/qwen" / args.checkpoint / "meta.json").read_text())
    prompts_path = ROOT / "tests/qwen" / args.checkpoint / "prompts.json"
    prompts = runs.corpus_prompts(prompts_path, set(args.cases) if args.cases else None)
    if args.mode == "teacher_forced":
        continuations = runs.teacher_forced_ids(
            prompts_path, prompts, args.checkpoint, meta["checkpoint"]["revision"],
            args.continuations)
    model, version = load_model(args.model_dir)
    run = runs.new_run("transformers", version, args.checkpoint,
                       meta["checkpoint"]["revision"], "bfloat16", args.mode)
    device = next(model.parameters()).device
    stop = eos_ids(args.model_dir)

    with torch.inference_mode():
        if args.mode == "greedy":
            for name, ids in prompts:
                generated = []
                finish = "length"
                context = torch.tensor([ids], device=device)
                past = None
                for _ in range(args.max_new_tokens):
                    out = model(input_ids=context, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    token = int(out.logits[0, -1].float().argmax())
                    generated.append(token)
                    if token in stop:
                        finish = "stop"
                        break
                    context = torch.tensor([[token]], device=device)
                run["cases"].append({"name": name, "prompt_ids": ids,
                                     "generated_ids": generated, "finish_reason": finish})
        elif args.mode == "teacher_forced":
            for name, ids in prompts:
                cont = continuations[name]
                logits = model(input_ids=torch.tensor([ids + cont], device=device)).logits[0]
                logprobs = torch.log_softmax(logits[len(ids) - 1:len(ids) - 1 + len(cont)].float(), -1)
                steps = []
                for row, target in zip(logprobs, cont):
                    values, indices = row.topk(args.top_k)
                    steps.append({"top": [[int(i), float(v)] for v, i in zip(values, indices)],
                                  "target_logprob": float(row[target])})
                run["cases"].append({"name": name, "prompt_ids": ids,
                                     "continuation_ids": cont, "steps": steps})
        else:
            for name, ids in prompts:
                logits = model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].float()
                probs = sampling_probs(logits, args.temperature, args.top_k, args.top_p)
                samples = []
                for seed in range(args.seeds):
                    generator = torch.Generator(device=probs.device).manual_seed(seed)
                    samples.append(int(torch.multinomial(probs, 1, generator=generator)))
                run["cases"].append({"name": name, "prompt_ids": ids,
                                     "temperature": args.temperature, "top_k": args.top_k,
                                     "top_p": args.top_p, "samples": samples})
    runs.save(args.out, run)


def sampling_probs(logits, temperature, top_k, top_p):
    import torch

    probs = torch.softmax(logits / temperature, -1)
    values, indices = probs.sort(descending=True)
    keep = torch.zeros_like(values, dtype=torch.bool)
    keep[:top_k] = True
    keep &= (values.cumsum(0) - values) < top_p
    filtered = torch.zeros_like(probs)
    filtered[indices[keep]] = values[keep]
    return filtered / filtered.sum()


if __name__ == "__main__":
    main()
