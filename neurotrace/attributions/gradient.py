"""Gradient saliency: the local sensitivity of the output to each input feature.

``score_i = mean_n | dy/dx_i |``. A first-order proxy: it reads the slope at the
operating point, not the finite effect of changing the feature. A feature with a steep
local slope but ~zero net effect (the near-cancelling gates of the ``suppressor``
regime) therefore gets a large score even though it is not causal -- the classic
failure that integrated gradients and causal patching were designed to avoid.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import Net


def attribute(net: Net, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    grad_pre = net.grad_output_wrt_pre(X)  # (n, n_units) = dy/dz
    grad_input = grad_pre @ net.W          # (n, d_in)   = dy/dx via the chain rule
    return np.abs(grad_input).mean(axis=0)
