"""End-to-end behaviour of the engine: batching, preemption, caching, stopping."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from nanoserve import LLM, EngineConfig, LLMEngine, SamplingParams, Tokenizer, load_model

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


def test_prompt_token_accounting_edge_cases(qwen2):
    path, _ = qwen2
    # 1-token prompt
    llm = LLM(path, EngineConfig(block_size=4, num_blocks=64))
    llm.generate([[5]], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
    assert llm.engine.stats.prompt_tokens == 1

    # Prefix-cache hit leaving exactly 1 uncached prompt token (prompt len 5, 4 cached)
    llm2 = LLM(path, EngineConfig(block_size=4, num_blocks=64))
    llm2.generate([[5, 6, 7, 8, 9]], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
    assert llm2.engine.stats.prompt_tokens == 5
    llm2.generate([[5, 6, 7, 8, 10]], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
    assert llm2.engine.stats.prompt_tokens == 6

    # Chunked prefill ending in a 1-token chunk (prompt len 5, budget 4 -> chunks 4 and 1)
    llm3 = LLM(path, EngineConfig(block_size=4, num_blocks=64, max_num_batched_tokens=4))
    llm3.generate([[5, 6, 7, 8, 9]], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
    assert llm3.engine.stats.prompt_tokens == 5

    # Preemption recomputes prompt + generated tokens, but only prompt tokens count
    prompts = random_prompts(6, 5, 20, seed=19)
    llm4 = LLM(path, EngineConfig(block_size=4, num_blocks=20, max_num_batched_tokens=16))
    llm4.generate(prompts, SamplingParams(max_tokens=20, temperature=0, ignore_eos=True))
    assert llm4.engine.scheduler.num_preemptions > 0
    total_prompt = sum(len(p) for p in prompts)
    total_generated = llm4.engine.stats.generation_tokens
    assert llm4.engine.stats.prompt_tokens >= total_prompt
    assert llm4.engine.stats.prompt_tokens < total_prompt + total_generated


def test_identical_prompts_in_one_step_are_computed_once(qwen2):
    """The second copy reads K/V that the first writes in the very same forward pass."""
    path, hf = qwen2
    prompt = random_prompts(1, 41, 41, seed=20)[0]
    llm = LLM(path, block_size=4, num_blocks=256, max_num_batched_tokens=512)
    outs = llm.generate([prompt] * 5 + [[*prompt[:20], 7, 8, 9]], GREEDY)
    expected = hf_greedy(hf, prompt, 24)
    assert [o.token_ids for o in outs[:5]] == [expected] * 5
    assert outs[5].token_ids == hf_greedy(hf, [*prompt[:20], 7, 8, 9], 24)
    assert llm.engine.stats.prompt_tokens == 41 + 4 * 1 + 3
    assert [o.num_cached_tokens for o in outs] == [0, 40, 40, 40, 40, 20]


def test_a_failed_step_does_not_poison_the_cache(qwen2, monkeypatch):
    path, hf = qwen2
    prompts = random_prompts(3, 20, 30, seed=21)
    llm = LLM(path, block_size=4, num_blocks=128, max_num_batched_tokens=24)
    engine = llm.engine
    ids = [engine.add_request(p, GREEDY) for p in prompts]
    real, calls = engine.runner.execute, iter(range(100))

    def flaky(sched):
        if next(calls) in (0, 5):
            raise RuntimeError("out of memory")
        return real(sched)

    monkeypatch.setattr(engine.runner, "execute", flaky)
    final, failures = {}, 0
    while engine.has_unfinished_requests():
        try:
            final.update({o.request_id: o.token_ids for o in engine.step()})
        except RuntimeError:
            failures += 1
    assert failures == 2
    assert [final[i] for i in ids] == [hf_greedy(hf, p, 24) for p in prompts]


def test_generate_leaves_nothing_behind_after_an_error(qwen2, monkeypatch):
    path, _ = qwen2
    llm = LLM(path, block_size=4, num_blocks=64)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        llm.generate([[5, 6, 7], [5, 6, 99999]], GREEDY)
    assert not llm.engine.has_unfinished_requests()

    def interrupted(sched):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(llm.engine.runner, "execute", interrupted)
        with pytest.raises(KeyboardInterrupt):
            llm.generate([[5, 6, 7]], GREEDY)
    assert not llm.engine.has_unfinished_requests() and llm.engine.kv.usage == 0
    assert len(llm.generate([[5, 6, 7]], GREEDY)) == 1


def test_llm_arguments_work_the_same_for_paths_and_models(qwen2, draft_checkpoint):
    path, _ = qwen2
    tok = Tokenizer.from_pretrained(path)
    base = EngineConfig(block_size=4, num_blocks=64)
    loaded = load_model(path, torch.float32, "cpu")
    draft = load_model(draft_checkpoint, torch.float32, "cpu")
    for model in (path, loaded):
        for draft_model in (draft_checkpoint, str(draft_checkpoint), draft):
            engine = LLM(model, base, tokenizer=tok, draft_model=draft_model, max_num_seqs=3).engine
            assert engine.speculative and engine.tokenizer is tok
            assert (engine.config.num_blocks, engine.config.max_num_seqs) == (64, 3)
        named = dataclasses.replace(base, draft_model=draft_checkpoint)
        assert LLM(model, named).engine.speculative
        assert not LLM(model, named, num_speculative_tokens=0).engine.speculative
    assert base.max_num_seqs == 64  # the caller's config is left alone
    with pytest.raises(TypeError, match="max_seqs"):
        LLM(loaded, max_seqs=3)


def test_kv_cache_memory_includes_the_draft_model(qwen2, draft_checkpoint):
    engine = LLM(qwen2[0], kv_cache_memory=1 << 20, draft_model=draft_checkpoint).engine
    caches = [t for c in (*engine.runner.caches, *engine.runner.draft_caches) for t in c]
    used = sum(t.numel() * t.element_size() for t in caches)
    assert 0.95 * (1 << 20) < used <= 1 << 20


def test_from_pretrained_forwards_revisions(qwen2, draft_checkpoint, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    path, _ = qwen2
    calls: list[tuple[str, str | None]] = []

    def fake_snapshot_download(repo_id, revision=None, allow_patterns=None):
        calls.append((repo_id, revision))
        return str(draft_checkpoint if "draft" in repo_id else path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    config = EngineConfig(
        block_size=4,
        num_blocks=64,
        revision="main-rev",
        draft_model="org/draft",
        draft_revision="draft-rev",
    )
    LLMEngine.from_pretrained("org/target", config)
    assert calls == [("org/target", "main-rev"), ("org/draft", "draft-rev")]
    calls.clear()
    LLMEngine.from_pretrained("org/target", config, revision="override-rev")
    assert calls == [("org/target", "override-rev"), ("org/draft", "draft-rev")]
