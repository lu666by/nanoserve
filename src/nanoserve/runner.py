"""Runs scheduled work through the model(s) and samples tokens.

With a draft model attached, each step for a decoding request is:

1. the draft catches up on tokens it has not seen (one, or two after a step
   in which every proposal was accepted) and proposes ``k`` tokens, one cheap
   forward pass each;
2. the target scores the last real token plus all ``k`` proposals in a single
   forward pass, giving ``k + 1`` next-token distributions;
3. rejection sampling keeps a prefix of the proposals and adds one token of
   its own, so every step emits between 1 and ``k + 1`` tokens while the
   output distribution stays exactly the target's.

The draft has its own KV cache but shares the target's block tables, so the
block manager, prefix cache and scheduler need to know nothing about it.
Prompt chunks are fed to both models in lockstep for the same reason.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .attention import BatchEntry, build_batch
from .block_manager import KVCacheManager
from .model import CausalLM, KVCache
from .request import Request
from .sampling import best_tokens, logits_to_probs, rejection_sample, sample
from .scheduler import SchedulerOutput


@dataclass
class StepResult:
    tokens: list[int]  # sampled tokens, in order (empty for a partial prompt chunk)
    num_accepted: int | None = None  # draft tokens kept, when speculating


class ModelRunner:
    def __init__(
        self,
        model: CausalLM,
        kv: KVCacheManager,
        *,
        kv_dtype: torch.dtype,
        device: torch.device | str,
        draft: CausalLM | None = None,
    ) -> None:
        self.model = model
        self.kv = kv
        self.device = torch.device(device)
        self.block_size = kv.block_size
        self.vocab_size = model.config.vocab_size
        self.caches = model.allocate_kv_cache(kv.num_blocks, kv.block_size, kv_dtype, device)
        self.draft = draft
        self.draft_caches: list[KVCache] = []
        if draft is not None:
            self.draft_caches = draft.allocate_kv_cache(
                kv.num_blocks, kv.block_size, kv_dtype, device
            )

    # -- forward passes ---------------------------------------------------

    @torch.inference_mode()
    def _forward(
        self,
        model: CausalLM,
        caches: list[KVCache],
        entries: Sequence[BatchEntry],
        logit_rows: Sequence[Sequence[int]],
    ) -> list[Tensor]:
        """Run one flat batch; return the logits requested for each entry."""
        input_ids, positions, meta = build_batch(entries, self.block_size, self.device)
        if model.config.vocab_size < self.vocab_size:
            # A token the draft does not know: any id will do, the target decides anyway.
            input_ids = input_ids.clamp(max=model.config.vocab_size - 1)
        hidden = model(input_ids, positions, meta, caches)
        index: list[int] = []
        offset = 0
        for entry, rows in zip(entries, logit_rows, strict=True):
            index.extend(offset + r for r in rows)
            offset += len(entry.token_ids)
        if not index:
            return [hidden.new_empty((0, 0)) for _ in entries]
        logits = model.compute_logits(hidden[torch.tensor(index, device=hidden.device)])
        logits = self._fit_vocab(logits)
        out, at = [], 0
        for rows in logit_rows:
            out.append(logits[at : at + len(rows)])
            at += len(rows)
        return out

    def _fit_vocab(self, logits: Tensor) -> Tensor:
        """Make a draft's logits line up with the target vocabulary."""
        vocab = logits.shape[-1]
        if vocab == self.vocab_size:
            return logits
        if vocab > self.vocab_size:  # never propose a token the target cannot score
            return logits[:, : self.vocab_size]
        pad = logits.new_full((logits.shape[0], self.vocab_size - vocab), float("-inf"))
        return torch.cat((logits, pad), dim=-1)

    # -- one engine step --------------------------------------------------

    def execute(self, sched: SchedulerOutput) -> dict[str, StepResult]:
        if self.draft is None:
            return self._execute_plain(sched)
        return self._execute_speculative(sched)

    def _table(self, req: Request) -> list[int]:
        return self.kv.block_table(req.request_id)

    def _execute_plain(self, sched: SchedulerOutput) -> dict[str, StepResult]:
        entries, rows, samplers = [], [], []
        for s in sched.scheduled:
            req, start = s.request, s.request.num_computed_tokens
            end = start + s.num_new_tokens
            entries.append(BatchEntry(req.all_token_ids[start:end], start, self._table(req)))
            done = end == req.num_tokens  # the prompt (or decode input) is fully in the cache
            rows.append([s.num_new_tokens - 1] if done else [])
            if done:
                samplers.append(req)
        logits = self._forward(self.model, self.caches, entries, rows)
        results = {s.request.request_id: StepResult([]) for s in sched.scheduled}
        picked = [lg for lg, r in zip(logits, rows, strict=True) if r]
        if samplers:
            tokens = self._sample(torch.cat(picked), samplers)
            for req, token in zip(samplers, tokens, strict=True):
                results[req.request_id].tokens.append(token)
        return results

    def _sample(self, logits: Tensor, reqs: Sequence[Request]) -> list[int]:
        if all(r.params.greedy for r in reqs):
            return [int(t) for t in best_tokens(logits)[1][:, 0].tolist()]
        probs = logits_to_probs(logits, [r.params for r in reqs])
        return sample(probs, [r.generator for r in reqs])

    def _execute_speculative(self, sched: SchedulerOutput) -> dict[str, StepResult]:
        assert self.draft is not None
        spec = [s for s in sched.scheduled if s.num_spec_tokens > 0]

        # 1. Draft: catch up on unseen tokens (prompt chunks in lockstep with the
        #    target) and propose the first token for every speculating request.
        entries, rows = [], []
        for s in sched.scheduled:
            req = s.request
            end = (
                req.num_tokens if s.num_spec_tokens else req.num_computed_tokens + s.num_new_tokens
            )
            start = req.draft_num_computed
            entries.append(BatchEntry(req.all_token_ids[start:end], start, self._table(req)))
            rows.append([end - start - 1] if s.num_spec_tokens else [])
        logits = [
            lg
            for lg, r in zip(
                self._forward(self.draft, self.draft_caches, entries, rows), rows, strict=True
            )
            if r
        ]

        proposals: dict[str, list[int]] = {s.request.request_id: [] for s in spec}
        draft_probs: dict[str, list[Tensor]] = {s.request.request_id: [] for s in spec}
        active = spec
        step_logits = torch.cat(logits) if logits else None
        j = 1
        while active and step_logits is not None:
            reqs = [s.request for s in active]
            probs = logits_to_probs(step_logits, [r.params for r in reqs])
            tokens = sample(probs, [r.generator for r in reqs])
            for s, token, row in zip(active, tokens, probs, strict=True):
                proposals[s.request.request_id].append(token)
                draft_probs[s.request.request_id].append(row)
            # 2. Draft: feed each proposal back in, one token per request per pass.
            active = [s for s in active if s.num_spec_tokens > j]
            if not active:
                break
            entries = [
                BatchEntry(
                    [proposals[s.request.request_id][-1]],
                    s.request.num_tokens + j - 1,
                    self._table(s.request),
                )
                for s in active
            ]
            out = self._forward(self.draft, self.draft_caches, entries, [[0]] * len(entries))
            step_logits = torch.cat(out)
            j += 1

        # 3. Target: prompt chunks and plain decodes as usual; for speculating
        #    requests, the last real token followed by the k proposals.
        entries, rows, samplers = [], [], []
        for s in sched.scheduled:
            req = s.request
            start = req.num_computed_tokens
            if s.num_spec_tokens:
                tokens = [req.all_token_ids[-1], *proposals[req.request_id]]
                entries.append(BatchEntry(tokens, start, self._table(req)))
                rows.append(list(range(len(tokens))))
            else:
                end = start + s.num_new_tokens
                entries.append(BatchEntry(req.all_token_ids[start:end], start, self._table(req)))
                done = end == req.num_tokens
                rows.append([s.num_new_tokens - 1] if done else [])
                if done:
                    samplers.append(req)
        target_logits = self._forward(self.model, self.caches, entries, rows)

        results = {s.request.request_id: StepResult([]) for s in sched.scheduled}
        plain = [
            lg
            for s, lg, r in zip(sched.scheduled, target_logits, rows, strict=True)
            if r and not s.num_spec_tokens
        ]
        if samplers:
            for req, token in zip(samplers, self._sample(torch.cat(plain), samplers), strict=True):
                results[req.request_id].tokens.append(token)

        # 4. Rejection sampling, request by request.
        for s, lg in zip(sched.scheduled, target_logits, strict=True):
            if not s.num_spec_tokens:
                continue
            req = s.request
            p = logits_to_probs(lg, [req.params] * lg.shape[0])
            q = torch.stack(draft_probs[req.request_id])
            tokens, accepted = rejection_sample(proposals[req.request_id], q, p, req.generator)
            results[req.request_id] = StepResult(tokens, accepted)
        return results
