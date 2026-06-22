"""Attribution methods: contracts and the per-feature behaviour they encode."""

import numpy as np
import pytest

from neurotrace.attributions import ATTRIBUTIONS, CAUSAL, PROXY, make_attribution
from neurotrace.circuits import make_circuit
from neurotrace.circuits.base import CAUSAL as CAUSAL_FEATS
from neurotrace.circuits.base import SUPPRESSOR
from neurotrace.config import Settings


def _circuit(name, n=1024, seed=0):
    return make_circuit(name, Settings(seed=seed).rng(1), n)


@pytest.mark.parametrize("method", ATTRIBUTIONS)
def test_shape_and_nonneg(method):
    c = _circuit("clean")
    rng = Settings(seed=0).rng(2)
    scores = make_attribution(method)(c.net, c.X, rng)
    assert scores.shape == (c.net.d_in,)
    assert np.all(scores >= 0.0)


@pytest.mark.parametrize("method", sorted(set(ATTRIBUTIONS) - {"random"}))
def test_causal_features_rank_top_on_clean(method):
    c = _circuit("clean")
    rng = Settings(seed=0).rng(2)
    scores = make_attribution(method)(c.net, c.X, rng)
    causal_min = min(scores[f] for f in CAUSAL_FEATS)
    other_max = max(scores[f] for f in range(c.net.d_in) if f not in CAUSAL_FEATS)
    assert causal_min > other_max


def test_gradient_overranks_suppressor_feature():
    c = _circuit("suppressor")
    rng = Settings(seed=0).rng(2)
    grad = make_attribution("gradient")(c.net, c.X, rng)
    # the planted suppressor feature beats a genuine causal feature for gradient
    assert grad[SUPPRESSOR[0]] > max(grad[f] for f in CAUSAL_FEATS)


def test_patching_ignores_suppressor_feature():
    c = _circuit("suppressor")
    rng = Settings(seed=0).rng(2)
    patch = make_attribution("patching")(c.net, c.X, rng)
    assert patch[SUPPRESSOR[0]] < min(patch[f] for f in CAUSAL_FEATS)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        make_attribution("bogus")


def test_registry_partition():
    assert CAUSAL.isdisjoint(PROXY)
    assert "random" not in CAUSAL and "random" not in PROXY
    assert CAUSAL | PROXY | {"random"} == set(ATTRIBUTIONS)
