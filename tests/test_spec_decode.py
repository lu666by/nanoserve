"""Speculative decoding: exact for greedy, distribution-preserving for sampling."""

from __future__ import annotations

import pytest
import torch

import nanoserve.runner as runner_module
from nanoserve import LLM, EngineConfig, SamplingParams, load_model
from nanoserve.sampling import logits_to_probs

from .conftest import hf_greedy, random_prompts, save_checkpoint


def spec_llm(target_path, draft_path, k=4, **kw):
    target = load_model(target_path, torch.float32, "cpu")
    draft = load_model(draft_path, torch.float32, "cpu")
    config = EngineConfig(
        block_size=4, num_blocks=kw.pop("num_blocks", 128), num_speculative_tokens=k, **kw
    )
    return LLM(target, config, draft_model=draft)


@pytest.mark.parametrize("k", [1, 3, 6])
def test_greedy_output_is_exactly_the_targets(qwen2, draft_checkpoint, k):
    path, hf = qwen2
    prompts = random_prompts(5, 4, 30, seed=12)
    params = SamplingParams(max_tokens=30, temperature=0, ignore_eos=True)
    llm = spec_llm(path, draft_checkpoint, k)
    outs = llm.generate(prompts, params)
    assert [o.token_ids for o in outs] == [hf_greedy(hf, p, 30) for p in prompts]
    assert llm.engine.stats.spec_steps > 0


def test_greedy_spec_survives_preemption_and_prefix_caching(qwen2, draft_checkpoint):
    path, hf = qwen2
    shared = random_prompts(1, 16, 16, seed=13)[0]
    prompts = [shared + tail for tail in random_prompts(6, 2, 20, seed=14)]
    params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)
    llm = spec_llm(path, draft_checkpoint, 3, num_blocks=30, max_num_batched_tokens=20)
    outs = llm.generate(prompts, params)
    assert llm.engine.scheduler.num_preemptions > 0
    assert llm.engine.kv.stats.hits > 0
    assert [o.token_ids for o in outs] == [hf_greedy(hf, p, 24) for p in prompts]


def test_tokens_the_draft_does_not_know(qwen2, tmp_path):
    """Vocabularies are padded differently; a prompt may use ids the draft has no row for."""
    path, hf = qwen2
    save_checkpoint("qwen2", tmp_path, seed=2, vocab_size=300)
    prompts = [[310, 5, 319, 6, 7], [8, 9, 300]]
    llm = spec_llm(path, tmp_path, 3)
    outs = llm.generate(prompts, SamplingParams(max_tokens=16, temperature=0, ignore_eos=True))
    assert [o.token_ids for o in outs] == [hf_greedy(hf, p, 16) for p in prompts]
    assert llm.engine.stats.spec_steps > 0


def test_a_perfect_draft_is_always_accepted(qwen2):
    path, _ = qwen2
    prompts = random_prompts(4, 5, 20, seed=15)
    for params in (
        SamplingParams(max_tokens=25, temperature=0, ignore_eos=True),
        SamplingParams(max_tokens=25, temperature=1.0, seed=0, ignore_eos=True),
    ):
        llm = spec_llm(path, path, 4)
        llm.generate(prompts, params)
        assert llm.engine.stats.acceptance_rate > 0.99
        # 1 token from the prompt's logits, then up to k + 1 per step
        assert llm.engine.stats.spec_steps <= 4 * -(-24 // 5)


def test_rejection_sampler_sees_correctly_aligned_distributions(
    qwen2, draft_checkpoint, monkeypatch
):
    """Every p and q handed to the rejection sampler equals an independent recomputation.

    Together with the statistical test of ``rejection_sample`` itself, this
    shows the sampled output follows the target distribution.
    """
    path, hf = qwen2
    from transformers import AutoModelForCausalLM

    hf_draft = AutoModelForCausalLM.from_pretrained(draft_checkpoint).eval()
    calls = []
    real = runner_module.rejection_sample

    def spy(drafts, q, p, generator):
        tokens, accepted = real(drafts, q, p, generator)
        calls.append((list(drafts), q.clone(), p.clone(), tokens))
        return tokens, accepted

    monkeypatch.setattr(runner_module, "rejection_sample", spy)
    prompt = random_prompts(1, 9, 9, seed=16)[0]
    params = SamplingParams(max_tokens=20, temperature=0.7, seed=5, ignore_eos=True)
    out = spec_llm(path, draft_checkpoint, 3).generate([prompt], params)[0]
    assert calls

    def probs(model, tokens):
        with torch.no_grad():
            logits = model(torch.tensor([tokens])).logits[0]
        return logits_to_probs(logits, [params] * len(tokens))

    context = prompt + out.token_ids[:1]  # the first token comes from the prefill
    for drafts, q, p, tokens in calls:
        n, k = len(context), len(drafts)
        torch.testing.assert_close(p, probs(hf, context + drafts)[n - 1 : n + k], atol=1e-4, rtol=0)
        torch.testing.assert_close(
            q, probs(hf_draft, context + drafts[:-1])[n - 1 : n - 1 + k], atol=1e-4, rtol=0
        )
        context = context + tokens
    assert context[len(prompt) :][: len(out.token_ids)] == out.token_ids
