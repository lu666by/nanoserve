"""Sampling parameters, logits processing, and speculative rejection sampling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

#: How many of the most likely tokens to search for the nucleus at first.
NUCLEUS_HEAD = 1024
#: Dividing by less overflows float32, and the distribution is one-hot long before that.
MIN_TEMPERATURE = 1e-30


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
        if not 0 <= self.temperature < math.inf:  # NaN fails this too
            raise ValueError("temperature must be a finite, non-negative number")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 (disabled) or a positive integer")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if self.seed is not None and not -(2**63) <= self.seed < 2**63:
            raise ValueError("seed must fit in a signed 64-bit integer")
        if any(not s for s in self.stop):
            raise ValueError("stop strings must be non-empty")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


def best_tokens(logits: Tensor) -> tuple[Tensor, Tensor]:
    """The largest logit of each row and its index, both ``[rows, 1]``.

    Every sampled token passes through here, so this is also where a model that
    overflowed is caught: NaN logits do not crash anything by themselves, they
    just turn into the same meaningless token over and over.
    """
    values, index = logits.max(dim=-1, keepdim=True)
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError(
            "the model produced NaN or infinite logits; "
            "if it runs in float16, use bfloat16 or float32 instead"
        )
    return values, index


def logits_to_probs(logits: Tensor, params: Sequence[SamplingParams]) -> Tensor:
    """Apply temperature, top-k, top-p and min-p, each row with its own settings.

    Greedy rows become one-hot distributions on the argmax.  This keeps
    speculative rejection sampling uniform: with one-hot ``p`` and ``q`` it
    reduces exactly to "accept while the draft agrees with the target's argmax".
    """
    logits = logits.float()
    best, argmax = best_tokens(logits)
    if all(sp.greedy for sp in params):
        return torch.zeros_like(logits).scatter_(1, argmax, 1.0)

    def column(values: Sequence[float]) -> Tensor:
        return torch.tensor(values, device=logits.device)[:, None]

    # With the largest logit shifted to 0, no temperature can overflow.
    x = (logits - best) / column([max(sp.temperature, MIN_TEMPERATURE) for sp in params])
    vocab = x.shape[-1]
    limits = [sp.top_k if 0 < sp.top_k < vocab else 0 for sp in params]
    if any(limits):
        kth = torch.topk(x, max(limits)).values.gather(1, column([max(k, 1) - 1 for k in limits]))
        x = x.masked_fill((x < kth) & column([k > 0 for k in limits]), float("-inf"))
    probs = torch.softmax(x, dim=-1)
    if nucleus := [row for row, sp in enumerate(params) if sp.top_p < 1]:
        probs[nucleus] = _nucleus(probs[nucleus], column([params[row].top_p for row in nucleus]))
    if any(sp.min_p > 0 for sp in params):
        floor = column([sp.min_p for sp in params]) * probs.amax(dim=-1, keepdim=True)
        probs = probs.masked_fill(probs < floor, 0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    if greedy := [row for row, sp in enumerate(params) if sp.greedy]:
        probs[greedy] = 0.0
        probs[greedy, argmax[greedy, 0]] = 1.0
    return probs


def _nucleus(probs: Tensor, top_p: Tensor, head: int = NUCLEUS_HEAD) -> Tensor:
    """Zero every token whose more likely rivals already hold ``top_p`` of the mass.

    The nucleus nearly always lies within the ``head`` most likely tokens, and
    finding those is ten times faster than sorting a 150k-token vocabulary.
    Only rows whose nucleus reaches past them have to look further.
    """
    top, order = torch.topk(probs, min(head, probs.shape[-1]))  # sorted, most likely first
    above = top.cumsum(dim=-1) - top  # the mass ranked above each token
    out = torch.zeros_like(probs).scatter_(1, order, top.masked_fill(above >= top_p, 0.0))
    if top.shape[-1] < probs.shape[-1]:
        wide = above[:, -1] < top_p[:, 0]  # even the last candidate belongs to the nucleus
        if bool(wide.any()):
            out[wide] = _nucleus(probs[wide], top_p[wide], head * 32)
    return out


def sample(probs: Tensor, generators: Sequence[torch.Generator]) -> list[int]:
    """Draw one token per row, each row from its own generator.

    Inverts the cumulative distribution at one uniform random number per row.
    (``torch.multinomial`` draws a random number for every entry of the
    vocabulary, which takes longer than all the rest of the sampler.)  The sums
    are in float64 because in float32 the tail of a large vocabulary is lost to
    rounding.  Rows need not be normalised.
    """
    if probs.device.type == "mps":  # has no float64
        probs = probs.cpu()
    cdf = probs.double().cumsum(dim=-1)
    targets = []
    for total, generator in zip(cdf[:, -1].tolist(), generators, strict=True):
        u = float(torch.rand((), dtype=torch.float64, generator=generator))
        # the product may round up to the total, which no cumulative mass exceeds
        targets.append(min(u * total, math.nextafter(total, 0.0)))
    column = torch.tensor(targets, dtype=torch.float64, device=cdf.device)[:, None]
    # The first token whose cumulative mass exceeds the target: its own mass is positive.
    return [int(t) for t in torch.searchsorted(cdf, column, right=True)[:, 0].tolist()]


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
    q, p, k = draft_probs, target_probs, len(draft_tokens)
    picked = torch.tensor(draft_tokens, dtype=torch.long, device=p.device)[:, None]
    p_x = p[:k].gather(1, picked)[:, 0].tolist()
    q_x = q.gather(1, picked)[:, 0].tolist()
    for i in range(k):
        u = float(torch.rand((), dtype=torch.float64, generator=generator))
        if q_x[i] > 0 and u * q_x[i] < p_x[i]:  # u < p/q without dividing
            continue
        residual = torch.clamp(p[i] - q[i], min=0.0)
        # residual mass is zero only when p == q, where rejection cannot happen
        dist = residual if float(residual.sum()) > 0 else p[i]
        return [*draft_tokens[:i], *sample(dist[None], [generator])], i
    return [*draft_tokens, *sample(p[k : k + 1], [generator])], k
