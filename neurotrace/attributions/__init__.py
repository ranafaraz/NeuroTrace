"""Attribution-method registry.

Each method maps ``(net, X, rng) -> per-feature importance scores``. They split into:

* ``PROXY``  -- cheap signals that each break on one planted decoy
  (``correlation`` under confounding, ``gradient`` under suppression);
* ``CAUSAL`` -- finite-effect / causal methods robust to both
  (``integrated_gradients``, ``patching``);
* the ``random`` chance baseline.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from neurotrace.attributions import (
    correlation,
    gradient,
    integrated_gradients,
    patching,
    random_attr,
)
from neurotrace.net import Net

Attribution = Callable[[Net, np.ndarray, "np.random.Generator"], np.ndarray]

_REGISTRY: dict[str, Attribution] = {
    "random": random_attr.attribute,
    "correlation": correlation.attribute,
    "gradient": gradient.attribute,
    "integrated_gradients": integrated_gradients.attribute,
    "patching": patching.attribute,
}

# The full ordered list shown in the eval table.
ATTRIBUTIONS: tuple[str, ...] = tuple(_REGISTRY)

# Faithful (finite-effect / causal) methods vs cheap proxies.
CAUSAL: frozenset[str] = frozenset({"integrated_gradients", "patching"})
PROXY: frozenset[str] = frozenset({"correlation", "gradient"})


def make_attribution(name: str) -> Attribution:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown attribution {name!r}; choose from {ATTRIBUTIONS}"
        ) from None


__all__ = ["ATTRIBUTIONS", "CAUSAL", "PROXY", "make_attribution", "Attribution"]
