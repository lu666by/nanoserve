"""Sampling parameters, logits processing, and speculative rejection sampling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class SamplingParams:
    """How to turn logits into tokens, and when to stop.

    ``temperature=0`` is greedy decoding.  ``seed`` makes a request
    reproducible on its own, whatever else is in the batch: every request
    draws from a private ``torch.Generator``.
    """

    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    include_stop_str_in_output: bool = False
    skip_special_tokens: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 (disabled) or a positive integer")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if any(not s for s in self.stop):
            raise ValueError("stop strings must be non-empty")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


def logits_to_probs(logits: Tensor, params: Sequence[SamplingParams]) -> Tensor:
    """Apply temperature, top-k, top-p and min-p row by row; return probabilities.

    Greedy rows become one-hot distributions on the argmax.  This keeps
    speculative rejection sampling uniform: with one-hot ``p`` and ``q`` it
    reduces exactly to "accept while the draft agrees with the target's argmax".
    """
    logits = logits.float()
    probs = torch.empty_like(logits)
    for row, sp in enumerate(params):
        x = logits[row]
        if sp.greedy:
            probs[row].zero_()
            probs[row, int(torch.argmax(x))] = 1.0
            continue
        x = x / sp.temperature
        if 0 < sp.top_k < x.shape[-1]:
            kth = torch.topk(x, sp.top_k).values[-1]
            x = x.masked_fill(x < kth, float("-inf"))
        if sp.top_p < 1.0:
            sorted_x, order = torch.sort(x, descending=True)
            sorted_p = torch.softmax(sorted_x, dim=-1)
            # drop a token once the mass ranked *above* it already reaches top_p
            drop = (sorted_p.cumsum(dim=-1) - sorted_p) >= sp.top_p
            x = x.masked_fill(torch.zeros_like(drop).scatter(0, order, drop), float("-inf"))
        p = torch.softmax(x, dim=-1)
        if sp.min_p > 0:
            p = p.masked_fill(p < sp.min_p * p.max(), 0.0)
            p = p / p.sum()
        probs[row] = p
    return probs


def sample(probs: Tensor, generators: Sequence[torch.Generator]) -> list[int]:
    """Draw one token per row, each row from its own generator."""
    probs = probs.cpu()
    return [
        int(torch.multinomial(probs[row], 1, generator=gen)) for row, gen in enumerate(generators)
    ]


def rejection_sample(
    draft_tokens: Sequence[int],
    draft_probs: Tensor,
    target_probs: Tensor,
    generator: torch.Generator,
) -> tuple[list[int], int]:
    """Speculative sampling (Leviathan et al. 2023; Chen et al. 2023).

    ``draft_probs``: [k, V], the distributions the ``k`` draft tokens were drawn
    from.  ``target_probs``: [k + 1, V], the target's distributions at the same
    positions plus one more.  Draft token ``i`` is kept with probability
    ``min(1, p_i(x) / q_i(x))``; at the first rejection a replacement is drawn
    from the normalised residual ``max(0, p_i - q_i)``; if all ``k`` survive, a
    bonus token is drawn from ``p_{k+1}``.  The emitted tokens are distributed
    exactly as if they had been sampled from the target one at a time.

    Returns ``(tokens, num_accepted)``; ``tokens`` has ``num_accepted + 1`` items.
    """
    q, p = draft_probs.cpu(), target_probs.cpu()
    out: list[int] = []
    for i, token in enumerate(draft_tokens):
        p_x, q_x = float(p[i, token]), float(q[i, token])
        u = float(torch.rand((), generator=generator))
        if q_x > 0 and u * q_x < p_x:  # u < p/q without dividing
            out.append(token)
            continue
        residual = torch.clamp(p[i] - q[i], min=0.0)
        total = float(residual.sum())
        # residual mass is zero only when p == q, where rejection cannot happen
        dist = residual / total if total > 0 else p[i]
        out.append(int(torch.multinomial(dist, 1, generator=generator)))
        return out, i
    out.append(int(torch.multinomial(p[len(draft_tokens)], 1, generator=generator)))
    return out, len(draft_tokens)
