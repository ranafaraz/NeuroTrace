"""Activation patching: the causal effect of corrupting each feature.

For each feature, replace it with its value in a corrupted reference run (all-zeros)
and measure how much the output moves: ``score_i = mean_n | y(x) - y(x with x_i:=0) |``.
This is the causal-tracing primitive -- it reads the *finite* effect of intervening on
the feature, so neither a merely correlated feature (``confounded``) nor a steep but
near-cancelling one (``suppressor``) can fool it. Both decoys move the output by ~0.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import Net


def attribute(net: Net, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = net.output(X)
    scores = np.zeros(X.shape[1])
    for i in range(X.shape[1]):
        corrupted = X.copy()
        corrupted[:, i] = 0.0  # patch in the reference (off) value for this feature
        scores[i] = np.abs(y - net.output(corrupted)).mean()
    return scores
