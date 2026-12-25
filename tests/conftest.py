"""Shared fixtures: tiny random checkpoints written by ``transformers`` itself.

Every architecture test starts from a model that ``transformers`` built and
saved, so loading, weight names and numerics are checked against the
reference implementation rather than against our own assumptions.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from aiohttp import web

transformers = pytest.importorskip("transformers")

VOCAB = 320
BASE = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=1024,
    initializer_range=0.1,  # large enough that greedy decoding has no near-ties
)
LLAMA3_ROPE = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,  # small, so every frequency band is exercised
}
ARCHS = ("llama", "llama-bias", "qwen2", "qwen3")

CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Paged attention stores the KV cache in fixed-size blocks.",
    "Continuous batching lets requests join and leave at every step.",
    "Speculative decoding drafts tokens with a small model and verifies them.",
    "Hello, world! 你好，世界。Grüße aus Köln. 🚀✨",
] * 20


def build_hf_model(arch: str, seed: int = 0, **overrides):
    torch.manual_seed(seed)
    t = transformers
    if arch == "llama":
        cfg = t.LlamaConfig(**{**BASE, "rope_scaling": LLAMA3_ROPE, **overrides})
        return t.LlamaForCausalLM(cfg).eval()
    if arch == "llama-bias":
        cfg = t.LlamaConfig(
            **{
                **BASE,
                "attention_bias": True,
                "mlp_bias": True,
                "tie_word_embeddings": True,
                "rope_scaling": {"rope_type": "linear", "factor": 2.0},
                **overrides,
            }
        )
        return t.LlamaForCausalLM(cfg).eval()
    if arch == "qwen2":
        cfg = t.Qwen2Config(**{**BASE, "tie_word_embeddings": True, **overrides})
        return t.Qwen2ForCausalLM(cfg).eval()
    if arch == "qwen3":
        cfg = t.Qwen3Config(**{**BASE, "head_dim": 32, **overrides})  # head_dim != hidden / heads
        return t.Qwen3ForCausalLM(cfg).eval()
    raise ValueError(arch)


def build_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    tok.save(str(path / "tokenizer.json"))
    config = {"bos_token": None, "eos_token": "<|im_end|>", "chat_template": CHATML}
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")


def save_checkpoint(arch: str, path: Path, seed: int = 0, **overrides):
    model = build_hf_model(arch, seed, **overrides)
    # No EOS: random models would stop at arbitrary points, which makes
    # comparisons depend on where each implementation happens to stop.
    model.config.eos_token_id = None
    model.generation_config.eos_token_id = None
    model.save_pretrained(path)
    build_tokenizer(path)
    return model


@pytest.fixture(scope="session")
def checkpoints(tmp_path_factory):
    """``{arch: (path, hf_model)}`` for every supported architecture."""
    out = {}
    for arch in ARCHS:
        path = tmp_path_factory.mktemp(arch)
        out[arch] = (path, save_checkpoint(arch, path))
    return out


@pytest.fixture(scope="session")
def qwen2(checkpoints):
    return checkpoints["qwen2"]


@pytest.fixture(scope="session")
def draft_checkpoint(tmp_path_factory):
    """A different random Qwen2 with the same vocabulary: a deliberately bad draft."""
    path = tmp_path_factory.mktemp("draft")
    save_checkpoint(
        "qwen2",
        path,
        seed=1,
        hidden_size=32,
        num_hidden_layers=1,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    return path


@contextlib.contextmanager
def running(app: web.Application) -> Iterator[str]:
    """Serve an aiohttp app from a background thread; yields its base URL."""
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app, handler_cancellation=True)
    ready = threading.Event()
    port: list[int] = []

    def run() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        port.append(site._server.sockets[0].getsockname()[1])  # type: ignore[union-attr]
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert ready.wait(30)
    try:
        yield f"http://127.0.0.1:{port[0]}"
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(30)


def hf_greedy(model, prompt: list[int], max_new_tokens: int) -> list[int]:
    ids = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=0,
        )
    return out[0, len(prompt) :].tolist()


def random_prompts(n: int, lo: int, hi: int, seed: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(lo, hi + 1, (n,), generator=g).tolist()
    return [torch.randint(3, VOCAB, (length,), generator=g).tolist() for length in lengths]
