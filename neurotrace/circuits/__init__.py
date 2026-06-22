"""Circuit factory: build a compiled network + dataset + ground truth by name."""

from __future__ import annotations

import numpy as np

from neurotrace.circuits.base import REGIMES, build_circuit
from neurotrace.types import Circuit

CIRCUITS: tuple[str, ...] = REGIMES


def make_circuit(name: str, rng: np.random.Generator, n_samples: int) -> Circuit:
    return build_circuit(name, rng, n_samples)


__all__ = ["CIRCUITS", "make_circuit", "build_circuit"]
