"""Differential tests: nanoserve's forward pass against ``transformers``.

The same random weights go through both implementations; logits must agree
to float32 rounding, whether a prompt is computed at once, in uneven chunks
on top of a partly filled cache, or mixed into one batch with other
sequences' decodes.
"""

from __future__ import annotations

import pytest
import torch

from nanoserve import EngineConfig, LLMEngine, load_model
from nanoserve.attention import BatchEntry

from .conftest import ARCHS, VOCAB, random_prompts

ATOL = 1e-4


def hf_logits(hf, tokens: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return hf(torch.tensor([tokens])).logits[0].float()


def make_engine(path, **kw):
    model = load_model(path, torch.float32, "cpu")
    return LLMEngine(model, EngineConfig(block_size=4, num_blocks=128, **kw))


def forward(engine, entries, rows):
    runner = engine.runner
    return runner._forward(runner.model, runner.caches, entries, rows)


@pytest.mark.parametrize("arch", ARCHS)
def test_prefill_logits_match(checkpoints, arch):
    path, hf = checkpoints[arch]
    engine = make_engine(path)
    tokens = random_prompts(1, 37, 37, seed=1)[0]
    # A scattered block table: paging must not care where blocks live.
    table = [17, 3, 90, 41, 8, 66, 12, 99, 50, 23]
    got = forward(engine, [BatchEntry(tokens, 0, table)], [list(range(len(tokens)))])[0]
    torch.testing.assert_close(got, hf_logits(hf, tokens), atol=ATOL, rtol=0)


@pytest.mark.parametrize("arch", ARCHS)
def test_chunked_prefill_and_decode_match(checkpoints, arch):
    path, hf = checkpoints[arch]
    engine = make_engine(path)
    tokens = random_prompts(1, 45, 45, seed=2)[0]
    ref = hf_logits(hf, tokens)
    table = list(range(40, 52))
    pos = 0
    for n in (5, 1, 1, 11, 3, 1, 23):  # chunks that straddle block boundaries
        got = forward(engine, [BatchEntry(tokens[pos : pos + n], pos, table)], [list(range(n))])[0]
        torch.testing.assert_close(got, ref[pos : pos + n], atol=ATOL, rtol=0)
        pos += n


@pytest.mark.parametrize("arch", ARCHS)
def test_mixed_batch_matches(checkpoints, arch):
    """Prefills, mid-prompt chunks and batched decodes in one flat batch."""
    path, hf = checkpoints[arch]
    engine = make_engine(path)
    a, b, c, d = random_prompts(4, 9, 30, seed=3)
    tables = {k: list(range(i * 10, i * 10 + 10)) for i, k in enumerate("abcd")}
    # Warm the cache: b and d have all but their last token cached, c has 5 tokens.
    forward(
        engine,
        [
            BatchEntry(b[:-1], 0, tables["b"]),
            BatchEntry(d[:-1], 0, tables["d"]),
            BatchEntry(c[:5], 0, tables["c"]),
        ],
        [[], [], []],
    )
    entries = [
        BatchEntry(b[-1:], len(b) - 1, tables["b"]),  # decode
        BatchEntry(a, 0, tables["a"]),  # whole prompt
        BatchEntry(d[-1:], len(d) - 1, tables["d"]),  # decode
        BatchEntry(c[5:], 5, tables["c"]),  # rest of a prompt
    ]
    rows = [[0], list(range(len(a))), [0], list(range(len(c) - 5))]
    got = forward(engine, entries, rows)
    torch.testing.assert_close(got[0], hf_logits(hf, b)[-1:], atol=ATOL, rtol=0)
    torch.testing.assert_close(got[1], hf_logits(hf, a), atol=ATOL, rtol=0)
    torch.testing.assert_close(got[2], hf_logits(hf, d)[-1:], atol=ATOL, rtol=0)
    torch.testing.assert_close(got[3], hf_logits(hf, c)[5:], atol=ATOL, rtol=0)


def test_tied_embeddings_stay_tied(checkpoints):
    model = load_model(checkpoints["qwen2"][0], torch.float32, "cpu")
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_untied_lm_head_is_loaded(checkpoints):
    path, hf = checkpoints["qwen3"]
    model = load_model(path, torch.float32, "cpu")
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    torch.testing.assert_close(model.lm_head.weight, hf.lm_head.weight)


def test_load_rejects_mismatched_checkpoint(tmp_path, checkpoints):
    import shutil

    from safetensors.torch import load_file, save_file

    src = checkpoints["llama"][0]
    for f in src.iterdir():
        if f.suffix != ".safetensors":
            shutil.copy(f, tmp_path / f.name)
    state = dict(load_file(src / "model.safetensors"))
    state.pop("model.layers.1.mlp.up_proj.weight")
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"missing=.*up_proj"):
        load_model(tmp_path, torch.float32, "cpu")


def test_vocab_bound_checked(checkpoints):
    engine = make_engine(checkpoints["qwen2"][0])
    with pytest.raises(ValueError, match="outside the vocabulary"):
        engine.add_request([1, 2, VOCAB])
