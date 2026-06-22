"""Correlational attribution: how strongly each feature co-varies with the output.

A purely statistical proxy -- it never queries the network's mechanism, only the joint
distribution of (feature, output) on the dataset. That is exactly why a non-causal
feature that is *correlated* with the output (the ``confounded`` regime) fools it.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import Net


def attribute(net: Net, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = net.output(X)
    yc = y - y.mean()
    y_std = float(np.sqrt((yc * yc).mean()))
    scores = np.zeros(X.shape[1])
    if y_std == 0.0:
        return scores
    for i in range(X.shape[1]):
        xi = X[:, i] - X[:, i].mean()
        xs = float(np.sqrt((xi * xi).mean()))
        if xs == 0.0:
            continue
        scores[i] = abs(float((xi * yc).mean()) / (xs * y_std))
    return scores
