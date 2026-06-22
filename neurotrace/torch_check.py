"""Optional PyTorch cross-check for the gradient-saliency attribution.

Rebuilds the compiled network as an equivalent ``torch`` module and recomputes the
mean ``|dy/dx|`` saliency with autograd, to confirm the hand-derived numpy Jacobian in
:meth:`neurotrace.net.Net.grad_output_wrt_pre` is correct. Imported lazily so torch is
never required for the offline benchmark; install with ``pip install "neurotrace[torch]"``.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import GATE, LINEAR, RELU, Net


def gradient_scores_torch(net: Net, X: np.ndarray) -> np.ndarray:
    import torch

    W = torch.tensor(net.W, dtype=torch.float64)
    b = torch.tensor(net.b, dtype=torch.float64)
    v = torch.tensor(net.v, dtype=torch.float64)
    gain = torch.tensor(net.gain, dtype=torch.float64)
    x = torch.tensor(X, dtype=torch.float64, requires_grad=True)

    z = x @ W.T + b
    cols = []
    for j, kind in enumerate(net.kinds):
        zj = z[:, j]
        if kind == RELU:
            cols.append(torch.relu(zj))
        elif kind == LINEAR:
            cols.append(zj)
        elif kind == GATE:
            cols.append(torch.sigmoid(gain[j] * zj))
        else:  # pragma: no cover
            raise ValueError(f"unknown activation {kind!r}")
    h = torch.stack(cols, dim=1)
    y = h @ v + net.c

    grad = torch.autograd.grad(y.sum(), x)[0]
    return grad.abs().mean(dim=0).detach().numpy()
