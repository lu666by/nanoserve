from __future__ import annotations

import pytest
import torch

from nanoserve.sampling import SamplingParams, logits_to_probs, rejection_sample, sample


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
    for _ in range(trials):
        drafts = [int(torch.multinomial(q[i], 1, generator=g)) for i in range(2)]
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
