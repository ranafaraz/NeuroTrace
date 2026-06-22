"""The core scientific claim, on a small seed budget for speed.

Full-strength assertions (with margins) live in the eval gate; these keep the
two-effect dissociation honest in the unit-test suite too.
"""

import numpy as np

from neurotrace.runner import run
from neurotrace.types import Config

SEEDS = 8
N = 512


def _mean(method, circuit):
    return float(np.mean([run(Config(method, circuit, "real", N, s, "numpy")).auroc
                          for s in range(SEEDS)]))


def test_confounding_breaks_correlation_only():
    assert _mean("correlation", "clean") > 0.95
    assert _mean("correlation", "confounded") < 0.85       # collapse
    assert _mean("correlation", "suppressor") > 0.95       # unaffected by the other decoy


def test_suppression_breaks_gradient_only():
    assert _mean("gradient", "clean") > 0.95
    assert _mean("gradient", "suppressor") < 0.85          # collapse
    assert _mean("gradient", "confounded") > 0.95          # unaffected by the other decoy


def test_patching_is_robust_everywhere():
    for circuit in ("clean", "confounded", "suppressor"):
        assert _mean("patching", circuit) > 0.95


def test_integrated_gradients_is_robust_everywhere():
    for circuit in ("clean", "confounded", "suppressor"):
        assert _mean("integrated_gradients", circuit) > 0.95


def test_random_is_chance():
    for circuit in ("clean", "confounded", "suppressor"):
        assert _mean("random", circuit) < 0.65
