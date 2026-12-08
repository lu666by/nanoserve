"""Checks against real checkpoints (CI downloads a few small ones).

Point ``NANOSERVE_TEST_MODELS`` at checkpoint directories, separated by the
OS path separator, to run them locally::

    NANOSERVE_TEST_MODELS=~/models/SmolLM2-135M-Instruct pytest tests/test_real_models.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from nanoserve import EngineConfig, LLMEngine, SamplingParams, Tokenizer
from nanoserve.attention import BatchEntry

PATHS = [p for p in os.environ.get("NANOSERVE_TEST_MODELS", "").split(os.pathsep) if p]
pytestmark = pytest.mark.skipif(not PATHS, reason="NANOSERVE_TEST_MODELS is not set")

TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "你好，请用一句话介绍你自己。",
    "Emoji 🚀 and accents: naïve café, Grüße.",
]
MESSAGES = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Name three prime numbers."},
]


@pytest.fixture(scope="module", params=PATHS, ids=lambda p: Path(p).name)
def checkpoint(request):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(request.param)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    return path, hf, AutoTokenizer.from_pretrained(path)


def test_tokenizer_and_chat_template_match_transformers(checkpoint):
    path, _, ref = checkpoint
    tok = Tokenizer.from_pretrained(path)
    for text in TEXTS:
        assert tok.encode(text) == ref(text).input_ids
        assert tok.decode(tok.encode(text)) == ref.decode(
            ref(text).input_ids, skip_special_tokens=True
        )
    rendered = ref.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True)
    assert tok.apply_chat_template(MESSAGES) == rendered
    assert tok.encode_chat(MESSAGES) == ref(rendered, add_special_tokens=False).input_ids


def test_logits_match_transformers(checkpoint):
    path, hf, _ = checkpoint
    engine = LLMEngine.from_pretrained(path, EngineConfig(block_size=16, num_blocks=64))
    tokens = engine.tokenizer.encode_chat(MESSAGES)
    with torch.no_grad():
        ref = hf(torch.tensor([tokens])).logits[0].float()
    runner = engine.runner
    table = list(range(63, 63 - 1 - len(tokens) // 16, -1))  # blocks in reverse order
    got = runner._forward(
        runner.model, runner.caches, [BatchEntry(tokens, 0, table)], [list(range(len(tokens)))]
    )[0]
    scale = ref.abs().max().item()
    assert (got - ref).abs().max().item() < 1e-4 * max(scale, 1.0) * 10
    assert torch.equal(got.argmax(-1), ref.argmax(-1))


def test_greedy_generation_matches_transformers(checkpoint):
    path, hf, _ = checkpoint
    engine = LLMEngine.from_pretrained(path, EngineConfig(block_size=16, num_blocks=128))
    prompts = [engine.tokenizer.encode_chat(MESSAGES), engine.tokenizer.encode(TEXTS[0])]
    for prompt in prompts:
        engine.add_request(prompt, SamplingParams(max_tokens=32, temperature=0))
    outs = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                outs[out.request_id] = out
    for i, prompt in enumerate(prompts):
        ids = torch.tensor([prompt])
        with torch.no_grad():
            # Plain greedy decoding: override the checkpoint's generation_config
            # (Qwen2.5-Instruct ships repetition_penalty=1.1, top_k=20, ...).
            ref = hf.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=32,
                repetition_penalty=1.0,
                top_p=None,
                top_k=None,
                temperature=None,
            )
        assert_same_greedy(hf, prompt, outs[f"req-{i}"].token_ids, ref[0, len(prompt) :].tolist())


def assert_same_greedy(hf, prompt: list[int], got: list[int], want: list[int]) -> None:
    """Identical greedy continuations, or a divergence at a numerical tie.

    Different kernels round differently.  When the top two logits are closer
    than that rounding, either token is a correct greedy choice, so at the
    first difference transformers' own logits must rank the two tokens
    within 1e-2 of each other.
    """
    if got == want:
        return
    pairs = enumerate(zip(got, want, strict=False))
    k = next((j for j, (a, b) in pairs if a != b), min(len(got), len(want)))
    assert k < len(got) and k < len(want), f"one output ended early at token {k}"
    with torch.no_grad():
        logits = hf(torch.tensor([prompt + want[:k]])).logits[0, -1].float()
    gap = (logits[want[k]] - logits[got[k]]).item()
    print(f"greedy outputs diverge at token {k}: logit gap {gap:.2e}")
    assert gap < 1e-2, f"diverged at token {k}: transformers prefers {want[k]} by {gap:.4f}"
