from __future__ import annotations

import random

import pytest
import torch

from nanoserve.sampling import (
    NUCLEUS_HEAD,
    SamplingParams,
    logits_to_probs,
    rejection_sample,
    sample,
)


def test_greedy_is_one_hot():
    logits = torch.tensor([[0.1, 3.0, -1.0, 2.9]])
    probs = logits_to_probs(logits, [SamplingParams(temperature=0)])
    assert probs.tolist() == [[0.0, 1.0, 0.0, 0.0]]


def test_top_k_top_p_min_p():
    logits = torch.log(torch.tensor([[0.5, 0.2, 0.15, 0.1, 0.05]]))
    top_k = logits_to_probs(logits, [SamplingParams(top_k=2)])[0]
    assert (top_k > 0).tolist() == [True, True, False, False, False]
    # nucleus: smallest set whose mass reaches 0.8 is {0.5, 0.2, 0.15}
    top_p = logits_to_probs(logits, [SamplingParams(top_p=0.8)])[0]
    assert (top_p > 0).tolist() == [True, True, True, False, False]
    torch.testing.assert_close(top_p[:3], torch.tensor([0.5, 0.2, 0.15]) / 0.85)
    min_p = logits_to_probs(logits, [SamplingParams(min_p=0.25)])[0]  # keep p >= 0.125
    assert (min_p > 0).tolist() == [True, True, True, False, False]


def one_row_at_a_time(
    logits: torch.Tensor, params: list[SamplingParams]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The textbook version: sort the whole vocabulary of every row.

    Also says which tokens are so close to the edge of the nucleus that it depends on how a CPU
    rounds whether they are in it.
    """
    rows, edge = [], torch.zeros_like(logits, dtype=torch.bool)
    for row, (x, sp) in enumerate(zip(logits, params, strict=True)):
        if sp.greedy:
            rows.append(torch.eye(len(x))[int(torch.argmax(x))])
            continue
        x = x / sp.temperature
        if 0 < sp.top_k < len(x):
            x = x.masked_fill(x < torch.topk(x, sp.top_k).values[-1], float("-inf"))
        if sp.top_p < 1:
            ranked, order = torch.sort(x, descending=True)
            p = torch.softmax(ranked, dim=-1)
            above = p.cumsum(dim=-1) - p
            x[order[above >= sp.top_p]] = float("-inf")
            edge[row, order] = (above - sp.top_p).abs() < 1e-5
        p = torch.softmax(x, dim=-1)
        p = p.masked_fill(p < sp.min_p * p.max(), 0.0)
        rows.append(p / p.sum())
    return torch.stack(rows), edge


@pytest.mark.parametrize("seed", range(12))
def test_a_mixed_batch_matches_processing_each_row_alone(seed):
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    vocab = rng.choice([7, 300, 5 * NUCLEUS_HEAD])
    params = [
        SamplingParams(
            temperature=rng.choice([0, 0.3, 1.0, 1.7]),
            top_k=rng.choice([-1, 1, 5, 50, vocab, 10**9]),
            top_p=rng.choice([1.0, 0.2, 0.9, 0.999]),
            min_p=rng.choice([0.0, 0.0, 0.05, 1.0]),
        )
        for _ in range(9)
    ]
    # from nearly uniform rows, whose nucleus is most of the vocabulary, to peaked ones
    logits = torch.randn(9, vocab, generator=g) * torch.linspace(0.01, 6, 9)[:, None]
    probs, (expected, edge) = logits_to_probs(logits, params), one_row_at_a_time(logits, params)
    probs = probs.where(~edge, expected)
    torch.testing.assert_close(probs, expected, atol=1e-6, rtol=1e-3)


def test_a_nucleus_wider_than_the_head_is_exact():
    vocab = 40 * NUCLEUS_HEAD  # wider than one widening step, too
    probs = logits_to_probs(torch.zeros(2, vocab), [SamplingParams(top_p=p) for p in (0.5, 0.95)])
    kept = (probs > 0).sum(dim=-1).tolist()
    assert kept == pytest.approx([0.5 * vocab, 0.95 * vocab], rel=1e-3)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2))


@pytest.mark.parametrize("temperature", [1e-300, 1e-40, 1e-8, 1e30])
def test_extreme_temperatures_stay_finite(temperature):
    logits = torch.tensor([[-90.0, 80.0, 79.9]])
    probs = logits_to_probs(logits, [SamplingParams(temperature=temperature)])[0]
    expected = [1 / 3, 1 / 3, 1 / 3] if temperature > 1 else [0.0, 1.0, 0.0]
    torch.testing.assert_close(probs, torch.tensor(expected))


def test_greedy_ties_go_to_the_first_token_in_any_batch():
    logits = torch.tensor([[1.0, 5.0, 5.0, 5.0]] * 2)  # bfloat16 logits tie all the time
    greedy, warm = SamplingParams(temperature=0), SamplingParams()
    assert logits_to_probs(logits, [greedy, greedy])[0].tolist() == [0, 1, 0, 0]
    assert logits_to_probs(logits, [warm, greedy])[1].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("temperature", [0, 1.0])
def test_a_model_that_overflowed_is_reported(temperature):
    logits = torch.tensor([[1.0, 2.0], [float("nan"), 1.0]])
    with pytest.raises(RuntimeError, match="float16"):
        logits_to_probs(logits, [SamplingParams(temperature=temperature)] * 2)


def test_samples_follow_the_distribution():
    g = torch.Generator().manual_seed(0)
    probs = torch.tensor([0.0, 0.5, 0.0, 0.3, 0.2, 0.0])
    n = 40000
    counts = torch.bincount(torch.tensor(sample(probs.expand(n, -1), [g] * n)), minlength=6)
    assert counts[[0, 2, 5]].tolist() == [0, 0, 0]
    torch.testing.assert_close(counts / n, probs, atol=4 * (0.25 / n) ** 0.5, rtol=0)


@pytest.mark.parametrize(("u", "token"), [(0.0, 1), (1 - 2**-53, 3)])
def test_the_ends_of_the_unit_interval_pick_possible_tokens(monkeypatch, u, token):
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(u, dtype=torch.float64))
    for total in (1.0, 1.0000001, 0.3, 7.0):
        probs = torch.tensor([[0.0, 0.25, 0.5, 0.25, 0.0]]) * total
        assert sample(probs, [torch.Generator()]) == [token]


def test_temperature_sharpens():
    logits = torch.tensor([[1.0, 2.0]])
    cold = logits_to_probs(logits, [SamplingParams(temperature=0.5)])[0]
    hot = logits_to_probs(logits, [SamplingParams(temperature=2.0)])[0]
    assert cold[1] > torch.softmax(logits[0], -1)[1] > hot[1]


def test_seeded_generators_are_independent_of_batch():
    probs = torch.softmax(torch.randn(3, 50, generator=torch.Generator().manual_seed(0)), -1)

    def gen(seed):
        return torch.Generator().manual_seed(seed)

    alone = sample(probs[1:2], [gen(7)])
    batched = sample(probs, [gen(1), gen(7), gen(3)])
    assert batched[1] == alone[0]


@pytest.mark.parametrize(
    "bad",
    [
        dict(max_tokens=0),
        dict(temperature=-1),
        dict(temperature=float("nan")),
        dict(temperature=float("inf")),
        dict(seed=2**63),
        dict(seed=-(2**63) - 1),
        dict(top_p=0),
        dict(top_k=0),
        dict(min_p=2),
        dict(stop=[""]),
    ],
)
def test_invalid_params(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_rejection_sampling_preserves_the_target_distribution():
    """Emitted tokens follow p, whatever q proposed (Leviathan et al., Theorem 1)."""
    g = torch.Generator().manual_seed(0)
    vocab, trials = 6, 30000
    p = torch.softmax(torch.randn(3, vocab, generator=g) * 1.5, -1)
    q = torch.softmax(torch.randn(2, vocab, generator=g) * 1.5, -1)
    first = torch.zeros(vocab)
    second = torch.zeros(vocab)
    accepted = 0
    for drafts in torch.multinomial(q, trials, replacement=True, generator=g).T.tolist():
        tokens, n = rejection_sample(drafts, q, p, g)
        first[tokens[0]] += 1
        accepted += n
        if len(tokens) > 1:
            second[tokens[1]] += 1
    tol = 4 * (0.25 / trials) ** 0.5  # four standard errors at worst
    torch.testing.assert_close(first / trials, p[0], atol=tol, rtol=0)
    # Given the first draft was accepted, the second emitted token follows p[1].
    torch.testing.assert_close(
        second / second.sum(), p[1], atol=4 * (0.25 / second.sum()) ** 0.5, rtol=0
    )
    # Expected acceptance of the first draft is sum(min(p, q)).
    # The first draft is accepted with probability sum(min(p, q)).
    expect = float(torch.minimum(p[0], q[0]).sum())
    assert accepted / trials >= expect - 0.02


def test_rejection_sampling_with_greedy_distributions():
    one_hot = torch.eye(5)
    p = one_hot[[2, 4, 1]]  # target argmaxes: 2, 4, then bonus 1
    q = one_hot[[2, 3]]  # draft agrees once, then disagrees
    tokens, n = rejection_sample([2, 3], q, p, torch.Generator())
    assert (tokens, n) == ([2, 4], 1)
    tokens, n = rejection_sample([2, 4], one_hot[[2, 4]], p, torch.Generator())
    assert (tokens, n) == ([2, 4, 1], 2)
