"""Compiled circuits: layout, ground truth, and the planted decoys per regime."""

import numpy as np
import pytest

from neurotrace.circuits import CIRCUITS, make_circuit
from neurotrace.circuits.base import CAUSAL, CONFOUNDER, D_IN, SUPPRESSOR
from neurotrace.config import Settings


def _build(name, seed=0, n=512):
    return make_circuit(name, Settings(seed=seed).rng(name and 1), n)


def test_all_regimes_build_with_consistent_shapes():
    for name in CIRCUITS:
        c = _build(name)
        assert c.X.shape == (512, D_IN)
        assert c.members.shape == (D_IN,)
        assert c.net.d_in == D_IN


def test_ground_truth_is_the_causal_features():
    c = _build("clean")
    assert [i for i, b in enumerate(c.members) if b] == list(CAUSAL)
    assert c.n_members == len(CAUSAL)


def test_unknown_regime_raises():
    with pytest.raises(ValueError):
        _build("nope")


def test_confounder_correlates_with_output_only_when_confounded():
    rng = np.random.default_rng(7)
    for name, expect_corr in (("clean", False), ("confounded", True)):
        c = make_circuit(name, rng, 4000)
        y = c.net.output(c.X)
        corr = abs(np.corrcoef(c.X[:, CONFOUNDER[0]], y)[0, 1])
        if expect_corr:
            assert corr > 0.4, (name, corr)
        else:
            assert corr < 0.1, (name, corr)


def test_suppressor_has_small_causal_effect_but_large_gradient():
    rng = np.random.default_rng(3)
    c = make_circuit("suppressor", rng, 4000)
    net, X = c.net, c.X
    f = SUPPRESSOR[0]
    # finite causal effect of corrupting the suppressor feature -> small
    corrupted = X.copy()
    corrupted[:, f] = 0.0
    effect = np.abs(net.output(X) - net.output(corrupted)).mean()
    # local gradient wrt the same feature -> large
    grad = np.abs(net.grad_output_wrt_pre(X) @ net.W).mean(axis=0)[f]
    assert effect < 0.3
    assert grad > 1.0
    assert grad > 3 * effect


def test_data_is_deterministic_for_a_seed():
    a = make_circuit("confounded", Settings(seed=5).rng(99), 256)
    b = make_circuit("confounded", Settings(seed=5).rng(99), 256)
    assert np.array_equal(a.X, b.X)
