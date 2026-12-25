"""How often are greedy answers the same as those of transformers, token for token?

100 short questions are answered with up to 64 tokens each: by ``transformers.generate``, one after
the other, and by nanoserve, 16 at a time, with prompts in pieces and a KV cache that is too small
for all of them.  Where two answers part, transformers' own logits say how close the two tokens
were.  For comparison, transformers also answers in batches of 16 and is held against itself.

    python benchmarks/same_tokens.py PATH_OR_NAME [...] --device cuda --dtype float32 bfloat16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from nanoserve import LLM, EngineConfig, SamplingParams

ASKED = (
    "What is {}?",
    "Explain {} to a child.",
    "Write two sentences about {}.",
    "Name three facts about {}.",
    "Why do people care about {}?",
    "Give me a title for a book about {}.",
    "What is the opposite of {}?",
    "Write a short poem about {}.",
    "Translate '{}' into French.",
    "Who should learn about {}, and why?",
)
ABOUT = (
    "the moon",
    "a prime number",
    "photosynthesis",
    "chess",
    "the French Revolution",
    "bread",
    "a suspension bridge",
    "jazz",
    "gravity",
    "the Pacific Ocean",
)
TOKENS = 64
BATCH = 16
PLAIN: dict[str, Any] = {  # overrides what a checkpoint's generation_config asks for
    "do_sample": False,
    "repetition_penalty": 1.0,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "max_new_tokens": TOKENS,
}


def ended(ids: list[int], stops: set[int]) -> list[int]:
    """An answer up to and including the token that ends it."""
    return next((ids[: i + 1] for i, token in enumerate(ids) if token in stops), ids)


@torch.no_grad()
def gap(hf: Any, prompt: list[int], want: list[int], got: list[int]) -> float:
    """How far apart transformers' logits put the first two tokens that differ."""
    k = next(i for i, (a, b) in enumerate(zip(want, got, strict=False)) if a != b)
    logits = hf(torch.tensor([prompt + want[:k]], device=hf.device)).logits[0, -1].float()
    return (logits[want[k]] - logits[got[k]]).abs().item()


@torch.no_grad()
def compare(name: str, device: str, dtype: str) -> None:
    config = EngineConfig(
        device=device, dtype=dtype, num_blocks=64, max_num_seqs=BATCH, max_num_batched_tokens=64
    )
    llm = LLM(name, config)
    questions = [how.format(what) for what in ABOUT for how in ASKED]
    prompts = [
        llm.engine.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in questions
    ]
    got = [
        out.token_ids
        for out in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=TOKENS))
    ]
    preempted = llm.engine.scheduler.num_preemptions

    hf = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device).eval()
    eos = hf.generation_config.eos_token_id
    stops = set(eos) if isinstance(eos, list) else {eos}
    pad = hf.generation_config.pad_token_id or min(stops)
    want, batched = [], []
    for prompt in prompts:
        ids = torch.tensor([prompt], device=device)
        out = hf.generate(ids, attention_mask=torch.ones_like(ids), pad_token_id=pad, **PLAIN)
        want.append(ended(out[0, len(prompt) :].tolist(), stops))
    for start in range(0, len(prompts), BATCH):
        some = prompts[start : start + BATCH]
        width = max(map(len, some))
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in some], device=device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in some], device=device)
        out = hf.generate(ids, attention_mask=mask, pad_token_id=pad, **PLAIN)
        batched += [ended(row, stops) for row in out[:, width:].tolist()]

    for who, answers in (("nanoserve", got), ("transformers in batches", batched)):
        gaps = [
            gap(hf, *three)
            for three in zip(prompts, want, answers, strict=True)
            if three[1] != three[2]
        ]
        widest = f"{max(gaps):.4f}" if gaps else "none"
        extra = f"{preempted} preemptions" if who == "nanoserve" else ""
        print(
            Path(name).name, device, dtype, who, f"{len(want) - len(gaps)} of {len(want)}", widest,
            extra, sep=" | ", flush=True,
        )  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("models", nargs="+", help="names on the Hugging Face hub, or folders")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", nargs="+", default=["float32", "bfloat16"])
    args = p.parse_args()
    print("model | device | precision | compared | same answers | widest gap of logits |")
    for name in args.models:
        for dtype in args.dtype:
            compare(name, args.device, dtype)


if __name__ == "__main__":
    main()
