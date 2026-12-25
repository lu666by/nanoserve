"""What turning logits into tokens costs per step, without the model.

A forward pass takes tens of milliseconds, so a sampler that sorts a 150k-token
vocabulary for every request can easily cost more than the model itself.  The
``textbook`` row does exactly that, and draws with ``torch.multinomial``.

    python benchmarks/sampling.py --vocab 151936 --batch 16
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import torch

from nanoserve.sampling import SamplingParams, logits_to_probs, sample

SETTINGS = {
    "temperature 0.8": SamplingParams(temperature=0.8),
    "temperature 0.8, top_p 0.9": SamplingParams(temperature=0.8, top_p=0.9),
    "temperature 0.8, top_k 50": SamplingParams(temperature=0.8, top_k=50),
}


def textbook(logits: torch.Tensor, generators: list[torch.Generator]) -> list[int]:
    """temperature 0.8, top_p 0.9, one row at a time."""
    out = []
    for x, generator in zip(logits / 0.8, generators, strict=True):
        ranked, order = torch.sort(x, descending=True)
        p = torch.softmax(ranked, dim=-1)
        p = p.masked_fill(p.cumsum(dim=-1) - p >= 0.9, 0.0).cpu()
        out.append(int(order[torch.multinomial(p, 1, generator=generator)]))
    return out


def milliseconds(step: Callable[[], object], repeat: int) -> float:
    step()  # warm-up
    start = time.perf_counter()
    for _ in range(repeat):
        step()
    return 1000 * (time.perf_counter() - start) / repeat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--vocab", type=int, default=151936, help="vocabulary size")
    ap.add_argument("--batch", type=int, default=16, help="requests sampled per step")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    # A few likely tokens above a long tail, as language models produce.
    logits = torch.randn(args.batch, args.vocab) * 2.5
    logits += 12 * (torch.rand(args.batch, args.vocab) > 0.9995)
    logits = logits.to(args.device)
    generators = [torch.Generator().manual_seed(i) for i in range(args.batch)]
    print(
        f"{args.batch} requests, vocabulary of {args.vocab:,}, {args.device}, "
        f"{torch.get_num_threads()} threads\n\n| settings | ms per step |\n|---|---:|"
    )
    for name, params in SETTINGS.items():
        rows = [params] * args.batch

        def step(rows: list[SamplingParams] = rows) -> object:
            return sample(logits_to_probs(logits, rows), generators)

        print(f"| {name} | {milliseconds(step, args.repeat):.1f} |")
    slow = milliseconds(lambda: textbook(logits, generators), max(1, args.repeat // 10))
    print(f"| temperature 0.8, top_p 0.9, textbook | {slow:.1f} |")


if __name__ == "__main__":
    main()
