"""AUROC metric: perfect, chance, inverted, ties, and degenerate inputs."""

import numpy as np

from neurotrace.metrics import auroc


def test_perfect_separation():
    scores = np.array([0.1, 0.2, 0.9, 0.8])
    labels = np.array([False, False, True, True])
    assert auroc(scores, labels) == 1.0


def test_inverted_separation():
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    labels = np.array([False, False, True, True])
    assert auroc(scores, labels) == 0.0


def test_chance_with_ties():
    # All scores identical -> every comparison is a tie -> 0.5.
    scores = np.ones(6)
    labels = np.array([True, True, True, False, False, False])
    assert auroc(scores, labels) == 0.5


def test_two_false_positives_above_all_positives():
    # 2 negatives at the very top, 4 positives, 6 negatives below -> 0.75 (matches the
    # benchmark's collapse signature).
    scores = np.array([9.0, 9.0, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0])
    labels = np.array([False, False, True, True, True, True,
                       False, False, False, False, False, False])
    assert abs(auroc(scores, labels) - 0.75) < 1e-9


def test_empty_class_returns_half():
    assert auroc(np.array([1.0, 2.0]), np.array([True, True])) == 0.5
    assert auroc(np.array([1.0, 2.0]), np.array([False, False])) == 0.5


def test_matches_brute_force_random():
    rng = np.random.default_rng(0)
    scores = rng.random(20)
    labels = rng.random(20) > 0.5
    pos, neg = scores[labels], scores[~labels]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    expected = wins / (len(pos) * len(neg))
    assert abs(auroc(scores, labels) - expected) < 1e-9
