"""Speculative decoding on a real target/draft pair: acceptance rate and speed-up.

    python benchmarks/spec_decode.py --target SmolLM2-360M-Instruct \
        --draft SmolLM2-135M-Instruct --k 1 2 4 6

Greedy decoding, so with and without speculation must produce identical
text -- the script checks that, too.  Prints a Markdown table.
"""

from __future__ import annotations

import argparse
import time

import torch

from nanoserve import LLM, EngineConfig, SamplingParams, load_model
from nanoserve.engine import EngineStats
from nanoserve.hub import resolve_model
from nanoserve.tokenizer import Tokenizer

PROMPTS = [
    "Write a Python function that checks whether a string is a palindrome.",
    "Explain why the sky is blue in two sentences.",
    "List the first ten prime numbers, separated by commas.",
    "Translate to French: The weather is nice today and I want to go for a walk.",
    "What is the difference between a list and a tuple in Python?",
    "Write a haiku about the ocean.",
    "Give three tips for writing clear technical documentation.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
]


def run(target, draft, tok, prompts, k, max_tokens, batch):
    config = EngineConfig(
        block_size=16, num_blocks=512, max_num_seqs=batch, num_speculative_tokens=k
    )
    llm = LLM(target, config, tokenizer=tok, draft_model=draft)
    params = SamplingParams(max_tokens=max_tokens, temperature=0)
    llm.generate(prompts[:1], SamplingParams(max_tokens=4, temperature=0))  # warm-up
    llm.engine.stats = EngineStats()
    start = time.perf_counter()
    outs = llm.generate(prompts, params)
    secs = time.perf_counter() - start
    tokens = sum(len(o.token_ids) for o in outs)
    return [o.token_ids for o in outs], tokens / secs, llm.engine.stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--batch", type=int, nargs="+", default=[1], help="max_num_seqs values")
    args = ap.parse_args()

    target_path = resolve_model(args.target)
    draft_path = resolve_model(args.draft)
    tok = Tokenizer.from_pretrained(target_path)
    target = load_model(target_path, torch.float32, "cpu")
    draft = load_model(draft_path, torch.float32, "cpu")
    prompts = [tok.encode_chat([{"role": "user", "content": p}]) for p in PROMPTS]
    print(
        f"target `{args.target}`, draft `{args.draft}`, {len(prompts)} chat prompts, "
        f"greedy, max {args.max_tokens} tokens, CPU fp32, "
        f"{torch.get_num_threads()} threads\n"
    )
    print("| batch | k | tokens/s | speed-up | acceptance | tokens/step |")
    print("|---:|---:|---:|---:|---:|---:|")
    for batch in args.batch:
        base_ids, base_rate, _ = run(target, None, tok, prompts, 0, args.max_tokens, batch)
        print(f"| {batch} | – | {base_rate:.1f} | 1.00× | – | 1.00 |")
        for k in args.k:
            ids, rate, stats = run(target, draft, tok, prompts, k, args.max_tokens, batch)
            assert ids == base_ids, "speculative greedy output differs from plain greedy"
            per_step = (stats.spec_accepted + stats.spec_steps) / max(stats.spec_steps, 1)
            print(
                f"| {batch} | {k} | {rate:.1f} | {rate / base_rate:.2f}× | "
                f"{stats.acceptance_rate:.0%} | {per_step:.2f} |"
            )


if __name__ == "__main__":
    main()
