#!/usr/bin/env python
"""
Sample a model dir on prompts of a training parquet, to read what the model writes before training on it.
Run through tools/sample_model.sbatch (one node, vLLM, no Ray, no trainer).

    python tools/sample_model.py --model DIR --data train.parquet --out samples.jsonl
        [--prompts 96] [--samples 2] [--max-tokens 16384] [--temperature 1.0] [--tp 4] [--seed 0] [--dry-run]

As in a training run: the prompt is the row's chat messages through the model dir's chat template with the generation
prompt, sent to vLLM as token ids; "response" is tokenizer.decode(response ids) with the special tokens kept, the
text the judge env gets from SkyRL (e.g. ...<|assistant|><|endoftext|>). Sampling: temperature as given, top_p 1,
no stop strings: a response ends at the end-of-sequence token or at --max-tokens (finish_reason "length").
Not as in a training run: --max-tokens defaults to 16,384 (so_openq_points: 61,440) to keep the job short.

Prompts: the first rows of each reward_spec.answer_format in turn, so every requested format is there.
One line per sample: uuid, answer_format, sample, prompt (messages), prompt_tokens, response, response_tokens,
finish_reason, response_ids. --dry-run: pick and tokenize the prompts, print the counts, no GPU.
"""
import argparse
import collections
import json

import pyarrow.parquet as pq


def pick(rows, n):
    """n rows: the first of each answer format in turn (file order within a format)."""
    by_format = collections.defaultdict(list)
    for r in rows:
        by_format[(r.get("reward_spec") or {}).get("answer_format") or "none"].append(r)
    out = []
    while len(out) < n and any(by_format.values()):
        for rows_of_format in by_format.values():
            if rows_of_format and len(out) < n:
                out.append(rows_of_format.pop(0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model dir (weights, config.json, tokenizer files)")
    ap.add_argument("--data", required=True, help="training parquet (prompt, reward_spec, extra_info)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=96)
    ap.add_argument("--samples", type=int, default=2, help="responses per prompt")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = pick(pq.read_table(args.data).to_pylist(), args.prompts)
    prompts = []
    for r in rows:
        ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True)
        prompts.append(list(ids if isinstance(ids, list) else ids["input_ids"]))
    formats = collections.Counter((r.get("reward_spec") or {}).get("answer_format") or "none" for r in rows)
    print("{} prompts x {} samples, prompt tokens {}..{}, formats {}".format(
        len(rows), args.samples, min(map(len, prompts)), max(map(len, prompts)), dict(formats)), flush=True)
    if args.dry_run:
        print("first prompt:", repr(tok.decode(prompts[0])))
        return

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16", gpu_memory_utilization=0.8,
              max_model_len=min(65536, max(map(len, prompts)) + args.max_tokens), seed=args.seed)
    sp = SamplingParams(n=args.samples, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens,
                        detokenize=False)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp)

    finish, lengths = collections.Counter(), []
    with open(args.out, "w", encoding="utf-8") as f:
        for r, p, o in zip(rows, prompts, outs):
            for k, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                finish[c.finish_reason] += 1
                lengths.append(len(ids))
                f.write(json.dumps({
                    "uuid": (r.get("extra_info") or {}).get("uuid"),
                    "answer_format": (r.get("reward_spec") or {}).get("answer_format"),
                    "sample": k, "prompt": r["prompt"], "prompt_tokens": len(p),
                    "response": tok.decode(ids), "response_tokens": len(ids),
                    "finish_reason": c.finish_reason, "response_ids": ids}, ensure_ascii=False) + "\n")
    lengths.sort()
    print("wrote {}: {} responses, finish {}, response tokens median {} max {}".format(
        args.out, len(lengths), dict(finish), lengths[len(lengths) // 2], lengths[-1]), flush=True)


if __name__ == "__main__":
    main()
