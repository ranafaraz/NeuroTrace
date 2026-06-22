"""Integrated gradients: the gradient averaged along the path from a baseline.

``score_i = mean_n | (x_i - x0_i) * mean_alpha dy/dx_i(x0 + alpha (x - x0)) |`` with an
all-zeros baseline ``x0``. By accumulating the slope across the whole path instead of
reading it once, IG recovers the *finite* effect of a feature -- so, unlike plain
gradient saliency, it is not fooled by the saturated near-cancelling gates of the
``suppressor`` regime (their integrated effect is ~0).
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import Net

STEPS = 32


def attribute(net: Net, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    baseline = np.zeros_like(X)  # corrupted reference: every feature switched off
    delta = X - baseline
    avg_grad = np.zeros_like(X)
    for s in range(STEPS):
        alpha = (s + 0.5) / STEPS  # midpoint Riemann sum
        z = net.pre(baseline + alpha * delta)
        grad_input = net.grad_at_pre(z) @ net.W
        avg_grad += grad_input
    avg_grad /= STEPS
    ig = delta * avg_grad
    return np.abs(ig).mean(axis=0)
