"""Core dataclasses shared across NeuroTrace.

A *circuit* is a compiled network paired with a dataset and the known ground-truth
membership mask (which hidden units the output causally depends on). An *attribution*
method scores every hidden unit for importance; the runner turns those scores into an
:class:`AttrResult` whose headline number is the AUROC of recovering the ground-truth
circuit. Everything downstream (metrics, eval harness, gate) reads these structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Circuit:
    """A compiled network plus the data and ground truth to score attributions on.

    ``net`` is the hand-built network, ``X`` the input dataset (``n_samples`` x
    ``d_in``), and ``members`` a boolean mask over hidden units that is ``True`` for
    exactly the units the scalar output causally depends on (nonzero readout weight).
    ``kinds`` labels each unit ("circuit", "distractor" or "dead") for reporting.
    """

    name: str
    net: object  # neurotrace.net.Net (avoid an import cycle)
    X: np.ndarray
    members: np.ndarray
    kinds: tuple[str, ...]

    @property
    def n_units(self) -> int:
        return int(self.members.shape[0])

    @property
    def n_members(self) -> int:
        return int(self.members.sum())


@dataclass
class AttrResult:
    """The outcome of running one attribution method on one circuit for one seed."""

    method: str
    circuit: str
    seed: int
    scores: np.ndarray  # per-unit importance, higher == more important
    members: np.ndarray  # ground-truth membership mask
    auroc: float = 0.0


@dataclass(frozen=True)
class Config:
    """A fully resolved experiment specification (what to run, deterministically)."""

    method: str
    circuit: str
    labels: str  # "real" | "scrambled"
    samples: int
    seed: int
    backend: str


@dataclass
class Aggregate:
    """Mean AUROC of one (method, circuit) cell across seeds, with its spread."""

    method: str
    circuit: str
    mean: float
    std: float
    per_seed: list[float] = field(default_factory=list)
