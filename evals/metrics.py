"""Aggregate attribution AUROC across seeds.

One number carries the whole thesis for a (method, circuit) cell: the mean AUROC of
recovering the ground-truth circuit over many seeds. A faithful method holds near 1.0
on every circuit; a fooled proxy drops toward chance on the circuit whose decoy it
falls for, and recovers on the ``clean`` control.
"""

from __future__ import annotations

import numpy as np

from neurotrace.runner import run
from neurotrace.types import Config


def aurocs(method: str, circuit: str, labels: str, samples: int, seeds: int) -> np.ndarray:
    return np.array(
        [run(Config(method, circuit, labels, samples, s, "numpy")).auroc for s in range(seeds)]
    )


def mean_auroc(method: str, circuit: str, samples: int, seeds: int,
               labels: str = "real") -> float:
    return float(aurocs(method, circuit, labels, samples, seeds).mean())


def std_auroc(method: str, circuit: str, samples: int, seeds: int,
              labels: str = "real") -> float:
    return float(aurocs(method, circuit, labels, samples, seeds).std())
