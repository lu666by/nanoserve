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
because ``max_model_len`` is capped at the cache size.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .block_manager import KVCacheManager
from .request import Request, RequestStatus


@dataclass
class ScheduledRequest:
    request: Request
    num_new_tokens: int  # tokens the target model computes this step
    num_spec_tokens: int = 0  # of which the last k are draft proposals


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledRequest] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)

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

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_num_batched_tokens

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            remaining = req.num_tokens - req.num_computed_tokens
            spec = self._spec_budget(req) if remaining == 1 else 0
            num_new = min(remaining + spec, budget)
            spec = max(0, min(spec, num_new - 1))
            while not self.kv.allocate_slots(req, num_new):
                victim = self.running.pop()
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is req:
                    break
            else:
                out.scheduled.append(ScheduledRequest(req, num_new, spec))
                budget -= num_new
                i += 1
                continue
            break  # the request itself was preempted: nothing smaller is left to try

        # Admit new work only when nothing had to be evicted this step.
        while (
            not out.preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.max_num_seqs
        ):
            req = self.waiting[0]
            hits, num_hit = self.kv.get_computed_blocks(req)
            num_new = min(req.num_tokens - num_hit, budget)
            if not self.kv.allocate_slots(req, num_new, hits):
                break
            self.waiting.popleft()
            self.kv.record_admission(req.num_tokens, num_hit)
            req.status = RequestStatus.RUNNING
            req.num_computed_tokens = req.draft_num_computed = num_hit
            if req.num_cached_tokens < 0:
                req.num_cached_tokens = num_hit
            self.running.append(req)
            out.scheduled.append(ScheduledRequest(req, num_new))
            budget -= num_new
        return out
