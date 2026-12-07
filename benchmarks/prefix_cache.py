"""Prefix caching: many requests that share a long system prompt.

Each request is a long shared prefix (a system prompt, few-shot examples, a
document) followed by a short question.  Requests arrive one after another,
like turns from different users, so time-to-first-token is dominated by
prefill -- unless the prefix's KV cache is still around.

    python benchmarks/prefix_cache.py --preset smollm2-135m --prefix 2048
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from throughput import PRESETS, make_checkpoint

from nanoserve import EngineConfig, LLMEngine, SamplingParams


def ttfts(path: str, prompts: list[list[int]], caching: bool, device: str) -> list[float]:
    engine = LLMEngine.from_pretrained(
        path,
        EngineConfig(
            device=device,
            block_size=16,
            kv_cache_memory=2 << 30,
            max_num_batched_tokens=4096,
            enable_prefix_caching=caching,
        ),
    )
    params = SamplingParams(max_tokens=8, temperature=0, ignore_eos=True)
    out = []
    for prompt in prompts:
        start = time.perf_counter()
        engine.add_request(prompt, params)
        first = None
        while engine.has_unfinished_requests():
            for o in engine.step():
                if first is None and o.new_token_ids:
                    first = time.perf_counter() - start
        out.append(first or 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="smollm2-135m")
    ap.add_argument("--prefix", type=int, default=2048, help="shared prefix length")
    ap.add_argument("--question", type=int, default=32, help="unique suffix length")
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rng = random.Random(0)
    vocab = PRESETS[args.preset]["vocab_size"]
    prefix = [rng.randrange(10, vocab) for _ in range(args.prefix)]
    prompts = [
        prefix + [rng.randrange(10, vocab) for _ in range(args.question)]
        for _ in range(args.requests)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        make_checkpoint(args.preset, Path(tmp), torch.float32)
        off = ttfts(tmp, prompts, False, args.device)
        on = ttfts(tmp, prompts, True, args.device)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    print(
        f"{args.preset}, prefix {args.prefix} + question {args.question} tokens, "
        f"{args.requests} sequential requests, {args.device}"
    )
    print(f"time to first token, caching off: {1000 * mean(off):7.1f} ms (mean)")
    print(
        f"time to first token, caching on:  {1000 * on[0]:7.1f} ms (first request), "
        f"{1000 * mean(on[1:]):7.1f} ms (mean of the rest)"
    )
    print(f"speed-up after the first request: {mean(off[1:]) / mean(on[1:]):.1f}x")


if __name__ == "__main__":
    main()
