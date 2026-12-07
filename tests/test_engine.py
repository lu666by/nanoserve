"""End-to-end behaviour of the engine: batching, preemption, caching, stopping."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from nanoserve import LLM, EngineConfig, LLMEngine, SamplingParams, load_model

from .conftest import hf_greedy, random_prompts

GREEDY = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)


@pytest.mark.parametrize("arch", ["llama", "qwen2", "qwen3"])
def test_greedy_matches_hf_under_memory_pressure(checkpoints, arch):
    """96 tokens of KV cache for six requests that need up to 64 each, 16 tokens per step."""
    path, hf = checkpoints[arch]
    prompts = random_prompts(6, 5, 40, seed=4)
    llm = LLM(path, EngineConfig(block_size=4, num_blocks=24, max_num_batched_tokens=16))
    outs = llm.generate(prompts, GREEDY)
    assert llm.engine.scheduler.num_preemptions > 0
    for prompt, out in zip(prompts, outs, strict=True):
        assert out.token_ids == hf_greedy(hf, prompt, 24)
        assert out.finish_reason == "length"


def test_prefix_cache_hits_change_nothing(qwen2):
    path, _ = qwen2
    system = random_prompts(1, 40, 40, seed=5)[0]
    prompts = [system + tail for tail in random_prompts(4, 3, 9, seed=6)]
    cached = LLM(path, EngineConfig(block_size=4, num_blocks=128))
    warm = cached.generate(prompts[:1], GREEDY)
    outs = cached.generate(prompts, GREEDY)
    assert warm[0].num_cached_tokens == 0
    assert all(o.num_cached_tokens >= 40 for o in outs)
    plain = LLM(path, EngineConfig(block_size=4, num_blocks=128, enable_prefix_caching=False))
    assert [o.token_ids for o in plain.generate(prompts, GREEDY)] == [o.token_ids for o in outs]
    assert cached.engine.kv.stats.hit_rate > 0.5


def test_seeded_sampling_does_not_depend_on_the_batch(qwen2):
    path, _ = qwen2
    llm = LLM(path, EngineConfig(block_size=4, num_blocks=128, max_num_batched_tokens=24))
    target = random_prompts(1, 12, 12, seed=7)[0]
    params = SamplingParams(max_tokens=16, temperature=0.8, top_p=0.9, seed=1234, ignore_eos=True)
    alone = llm.generate([target], params)[0].token_ids
    noise = random_prompts(5, 4, 30, seed=8)
    other = SamplingParams(max_tokens=20, temperature=1.0, ignore_eos=True)
    crowd = llm.generate(
        [*noise[:2], target, *noise[2:]], [other, other, params, other, other, other]
    )
    assert crowd[2].token_ids == alone
    unseeded = llm.generate([target, target], SamplingParams(max_tokens=16, ignore_eos=True))
    assert unseeded[0].token_ids != unseeded[1].token_ids


def test_stop_token_ids_and_eos(qwen2):
    path, _ = qwen2
    prompt = random_prompts(1, 10, 10, seed=9)[0]
    llm = LLM(path, EngineConfig(block_size=4, num_blocks=64))
    ref = llm.generate([prompt], GREEDY)[0].token_ids
    stop_at = ref[5]
    first = ref.index(stop_at)
    out = llm.generate([prompt], dataclasses.replace(GREEDY, stop_token_ids=[stop_at]))[0]
    assert out.token_ids == ref[: first + 1]
    assert (out.finish_reason, out.stop_reason) == ("stop", stop_at)

    model = load_model(path, torch.float32, "cpu")
    model.config = dataclasses.replace(model.config, eos_token_ids=(stop_at,))
    eos = LLM(model, EngineConfig(block_size=4, num_blocks=64))
    no_ignore = dataclasses.replace(GREEDY, ignore_eos=False)
    assert eos.generate([prompt], no_ignore)[0].token_ids == ref[: first + 1]
    assert eos.generate([prompt], GREEDY)[0].token_ids == ref


def test_stop_strings_cut_the_text(qwen2):
    path, _ = qwen2
    engine = LLMEngine.from_pretrained(path, EngineConfig(block_size=4, num_blocks=64))
    llm = LLM.__new__(LLM)
    llm.engine = engine
    params = SamplingParams(max_tokens=40, temperature=1.0, seed=11, ignore_eos=True)
    full = llm.generate("Paged attention stores", params)[0].text
    assert len(full) > 12
    stop = full[8:11]
    cut = full[: full.index(stop)]
    out = llm.generate("Paged attention stores", dataclasses.replace(params, stop=[stop]))[0]
    assert (out.text, out.finish_reason, out.stop_reason) == (cut, "stop", stop)
    kept = llm.generate(
        "Paged attention stores",
        dataclasses.replace(params, stop=[stop], include_stop_str_in_output=True),
    )[0]
    assert kept.text == cut + stop


def test_streamed_pieces_add_up_to_the_text(qwen2):
    path, _ = qwen2
    engine = LLMEngine.from_pretrained(path, EngineConfig(block_size=4, num_blocks=64))
    engine.add_request(
        "Hello, world! 你好", SamplingParams(max_tokens=40, seed=3, ignore_eos=True, stop=["zzz"])
    )
    pieces, final = [], None
    while engine.has_unfinished_requests():
        for out in engine.step():
            pieces.append(out.new_text)
            final = out
    assert final is not None and final.finished
    assert "".join(pieces) == final.text
    assert engine.tokenizer.decode(final.token_ids).rstrip("�") == final.text.rstrip("�")


def test_max_model_len_and_abort(qwen2):
    path, _ = qwen2
    engine = LLMEngine.from_pretrained(
        path, EngineConfig(block_size=4, num_blocks=64, max_model_len=32)
    )
    with pytest.raises(ValueError, match="limit is 31"):
        engine.add_request(list(range(3, 35)))
    engine.add_request(list(range(3, 33)), SamplingParams(max_tokens=10, ignore_eos=True))
    outs = []
    while engine.has_unfinished_requests():
        outs += engine.step()
    assert outs[-1].finish_reason == "length" and len(outs[-1].token_ids) == 2

    rid = engine.add_request(list(range(3, 20)), SamplingParams(max_tokens=10, ignore_eos=True))
    engine.step()
    assert engine.kv.usage > 0
    engine.abort_request(rid)
    assert engine.kv.usage == 0 and not engine.has_unfinished_requests()


def test_chat_uses_the_template(qwen2):
    path, _ = qwen2
    llm = LLM(path, EngineConfig(block_size=4, num_blocks=64))
    tok = llm.engine.tokenizer
    ids = tok.encode_chat([{"role": "user", "content": "hi"}])
    assert ids[0] == tok.token_to_id("<|im_start|>")
    out = llm.chat([{"role": "user", "content": "hi"}], SamplingParams(max_tokens=5, seed=0))
    assert out[0].prompt_token_ids == ids
