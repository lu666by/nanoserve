"""Continuous batching under a token budget.

There are no separate prefill and decode phases.  Every step the scheduler
hands out a budget of ``max_num_batched_tokens``: first to running requests
(one token each for decoding, ``1 + k`` with speculative decoding, or the
next chunk of a long prompt), then to waiting requests in arrival order.  A
prompt longer than what is left of the budget is split across steps (chunked
prefill), so a 10k-token prompt never freezes the requests that are already
streaming.  Requests join and leave the batch at every step.

When the KV cache runs out, the most recently admitted running request is
preempted: its blocks are released and it goes back to the front of the
queue, to be recomputed later.  Its blocks stay in the prefix cache until
they are reused, so a preempted request often gets most of its work back for
free.  The oldest request is never preempted for a younger one, which
guarantees progress: a request that has the cache to itself always fits,
because ``max_model_len`` is capped at the cache size.  Draft tokens are
never worth a preemption: a request that cannot get blocks for them decodes
without them.

Whenever the scheduler gives less than was asked for, it says why
(:class:`Limit`), and a preemption names the request that needed the block.
Nothing depends on that; it is there for the flight recorder (``trace.py``).
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field

from .block_manager import KVCacheManager
from .request import Request, RequestStatus


class Limit(enum.Enum):
    """What kept a request from getting more, or from being admitted."""

    BUDGET = "budget"  # max_num_batched_tokens are handed out
    SEQS = "seqs"  # max_num_seqs requests are running
    BLOCKS = "blocks"  # not enough free KV cache blocks
    PREEMPTION = "preemption"  # nobody is admitted in a step that had to preempt
    LENGTH = "length"  # so close to its own token limit that more drafts would overshoot


@dataclass
class ScheduledRequest:
    request: Request
    num_new_tokens: int  # tokens the target model computes this step
    num_spec_tokens: int = 0  # of which the last k are draft proposals
    cut_by: Limit | None = None  # why there are not more of them


@dataclass
class Preemption:
    victim: Request
    needed_by: Request  # who needed a block; the victim itself if nobody younger was left


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledRequest] = field(default_factory=list)
    preempted: list[Preemption] = field(default_factory=list)
    evicted: list[int] = field(default_factory=list)  # cached blocks that were overwritten
    held_back: Limit | None = None  # why the first request in the queue was not admitted

    @property
    def num_tokens(self) -> int:
        return sum(s.num_new_tokens for s in self.scheduled)


class Scheduler:
    def __init__(
        self,
        kv: KVCacheManager,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_model_len: int,
        num_spec_tokens: int = 0,
    ) -> None:
        if max_num_batched_tokens < 1 + num_spec_tokens:
            raise ValueError("max_num_batched_tokens must cover one decode step")
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.num_spec_tokens = num_spec_tokens
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.num_preemptions = 0

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def remove(self, req: Request) -> None:
        """Take a finished or aborted request out of the queues and free its blocks."""
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free(req)

    def _spec_budget(self, req: Request) -> int:
        """How many draft tokens a decoding request may verify this step."""
        if not self.num_spec_tokens:
            return 0
        # Each step emits at most k + 1 tokens; never overshoot either limit.
        left = min(
            req.params.max_tokens - req.num_output_tokens,
            self.max_model_len - req.num_tokens,
        )
        return max(0, min(self.num_spec_tokens, left - 1))

    def _preempt(self, req: Request) -> None:
        self.kv.free(req, keep_hashes=True)
        req.status = RequestStatus.WAITING
        req.num_computed_tokens = 0
        req.draft_num_computed = 0
        req.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(req)

    def restart_all(self) -> None:
        """After a failed step: nothing in the KV cache can be trusted, so recompute it all."""
        while self.running:
            self._preempt(self.running.pop())
        self.kv.forget_prefixes()

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_num_batched_tokens

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            remaining = req.num_tokens - req.num_computed_tokens
            spec, cut = 0, None
            if remaining == 1:
                spec = self._spec_budget(req)
                cut = Limit.LENGTH if spec < self.num_spec_tokens else None
            num_new = remaining + spec
            if num_new > budget:
                num_new, cut = budget, Limit.BUDGET
            spec = max(0, min(spec, num_new - 1))
            while not self.kv.allocate_slots(req, num_new):
                if spec:  # give up the draft tokens before evicting anybody
                    num_new, spec, cut = num_new - spec, 0, Limit.BLOCKS
                    continue
                victim = self.running.pop()
                self._preempt(victim)
                out.preempted.append(Preemption(victim, needed_by=req))
                if victim is req:
                    break
            else:
                self.kv.cache_blocks(req, req.num_computed_tokens + num_new - spec)
                out.scheduled.append(ScheduledRequest(req, num_new, spec, cut))
                budget -= num_new
                i += 1
                continue
            break  # the request itself was preempted: nothing smaller is left to try

        while self.waiting:
            if out.preempted:  # admit new work only when nobody had to give way
                out.held_back = Limit.PREEMPTION
                break
            if budget == 0:
                out.held_back = Limit.BUDGET
                break
            if len(self.running) >= self.max_num_seqs:
                out.held_back = Limit.SEQS
                break
            req = self.waiting[0]
            hits, num_hit = self.kv.get_computed_blocks(req)
            num_new, cut = req.num_tokens - num_hit, None
            if num_new > budget:
                num_new, cut = budget, Limit.BUDGET
            if not self.kv.allocate_slots(req, num_new, hits):
                out.held_back = Limit.BLOCKS
                break
            self.waiting.popleft()
            self.kv.record_admission(req.num_tokens, num_hit)
            req.status = RequestStatus.RUNNING
            req.num_computed_tokens = req.draft_num_computed = num_hit
            if req.num_cached_tokens < 0:
                req.num_cached_tokens = num_hit
            self.running.append(req)
            self.kv.cache_blocks(req, num_hit + num_new)  # the next in line may share them
            out.scheduled.append(ScheduledRequest(req, num_new, cut_by=cut))
            budget -= num_new
        out.evicted = self.kv.pool.take_evicted()
        return out
