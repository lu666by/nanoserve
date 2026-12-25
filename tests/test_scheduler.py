from __future__ import annotations

import torch

from nanoserve.block_manager import KVCacheManager
from nanoserve.request import Request
from nanoserve.sampling import SamplingParams
from nanoserve.scheduler import Scheduler


def make_request(rid: str, prompt_len: int, max_tokens: int = 100, first: int = 1) -> Request:
    return Request(
        rid,
        list(range(first, first + prompt_len)),
        SamplingParams(max_tokens=max_tokens),
        torch.Generator(),
    )


def run_step(sched: Scheduler) -> dict[str, int]:
    """Schedule and pretend to run: returns ``{request: tokens computed}``."""
    out = sched.schedule()
    for s in out.scheduled:
        req = s.request
        req.num_computed_tokens += s.num_new_tokens - s.num_spec_tokens
        if req.num_computed_tokens == req.num_tokens:
            req.append_token(7)
        sched.kv.cache_blocks(req, req.num_computed_tokens)
    return {s.request.request_id: s.num_new_tokens for s in out.scheduled}


def make_scheduler(num_blocks=64, block_size=4, budget=32, max_seqs=8, spec=0, max_len=1000):
    kv = KVCacheManager(num_blocks, block_size)
    return Scheduler(
        kv,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=budget,
        max_model_len=max_len,
        num_spec_tokens=spec,
    )


def test_long_prompt_is_chunked_while_others_decode():
    sched = make_scheduler(budget=16)
    sched.add(make_request("short", 4))
    sched.add(make_request("long", 40, first=100))  # nothing to share with "short"
    assert run_step(sched) == {"short": 4, "long": 12}
    # "short" now decodes one token per step while "long" keeps prefilling.
    assert run_step(sched) == {"short": 1, "long": 15}
    assert run_step(sched) == {"short": 1, "long": 13}
    assert run_step(sched) == {"short": 1, "long": 1}


def test_budget_and_batch_size_are_respected():
    sched = make_scheduler(budget=20, max_seqs=3)
    for i in range(6):
        sched.add(make_request(f"r{i}", 6))
    for _ in range(10):
        out = sched.schedule()
        assert out.num_tokens <= 20
        assert len(sched.running) <= 3
        for s in out.scheduled:
            s.request.num_computed_tokens += s.num_new_tokens
            if s.request.num_computed_tokens == s.request.num_tokens:
                s.request.append_token(7)


def test_youngest_request_is_preempted_and_requeued_first():
    sched = make_scheduler(num_blocks=6, block_size=4, budget=64)
    old, young = make_request("old", 8), make_request("young", 8)
    sched.add(old)
    sched.add(young)
    run_step(sched)  # both prompts in: 2 + 2 blocks + room for 2 more
    while not sched.num_preemptions:
        run_step(sched)
    assert young.status.value == "waiting" and sched.waiting[0] is young
    assert young.num_computed_tokens == 0 and young.num_preemptions == 1
    assert old.status.value == "running"


def test_preempted_request_gets_its_prefix_back_from_the_cache():
    sched = make_scheduler(num_blocks=7, block_size=4, budget=64)
    old, young = make_request("old", 12), make_request("young", 9)
    sched.add(old)
    sched.add(young)
    while not sched.num_preemptions:
        run_step(sched)
    while old.num_output_tokens < 5:
        run_step(sched)
    sched.remove(old)  # finishes; its blocks become free
    run_step(sched)
    assert young.status.value == "running"
    assert sched.kv.stats.hits > 0  # readmitted from cached blocks


def test_draft_tokens_are_given_up_before_a_request_is_preempted():
    # Two prompts of 2 blocks; decoding takes a third block each, and that is all there is.
    sched = make_scheduler(num_blocks=6, block_size=4, spec=4)
    old, young = make_request("old", 8), make_request("young", 8)
    sched.add(old)
    sched.add(young)
    run_step(sched)
    out = sched.schedule()  # 1 + 4 tokens would need a fourth block
    assert [(s.request.request_id, s.num_new_tokens, s.num_spec_tokens) for s in out.scheduled] == [
        ("old", 5, 4),
        ("young", 1, 0),
    ]
    assert not out.preempted and sched.num_preemptions == 0


def test_requests_admitted_together_share_their_prefix():
    sched = make_scheduler(budget=64)
    for i in range(3):
        sched.add(make_request(f"r{i}", 13))
    # Three full blocks are computed once; the rest only compute what follows them.
    assert run_step(sched) == {"r0": 13, "r1": 1, "r2": 1}
    tables = [sched.kv.block_table(f"r{i}")[:3] for i in range(3)]
    assert tables[0] == tables[1] == tables[2]


def test_spec_tokens_are_capped_by_limits():
    sched = make_scheduler(spec=4, max_len=14)
    req = make_request("a", 8, max_tokens=3)
    sched.add(req)
    run_step(sched)  # prefill, first token sampled
    out = sched.schedule()
    # 2 tokens left before max_tokens: verify at most 1 draft token.
    assert [(s.num_new_tokens, s.num_spec_tokens) for s in out.scheduled] == [(2, 1)]

    sched2 = make_scheduler(spec=4, max_len=11)
    req2 = make_request("b", 8)
    sched2.add(req2)
    run_step(sched2)  # 9 tokens known; 2 more allowed before max_model_len
    out = sched2.schedule()
    assert [(s.num_new_tokens, s.num_spec_tokens) for s in out.scheduled] == [(2, 1)]
