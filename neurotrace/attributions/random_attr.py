"""Random attribution: the chance baseline (importance ~ U(0, 1) per feature).

Its AUROC should sit at ~0.5 on every circuit -- the floor any real method must clear.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import Net


def attribute(net: Net, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.random(X.shape[1])
