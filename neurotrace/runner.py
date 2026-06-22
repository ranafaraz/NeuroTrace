"""Run one attribution method on one circuit and assemble an :class:`AttrResult`.

The dataset and the (optionally scrambled) ground-truth labels depend only on the
circuit and seed -- never on the method -- so every method is scored on identical
inputs for a fair comparison. The headline number is the AUROC of the method's
per-feature scores against the ground-truth circuit.
"""

from __future__ import annotations

import numpy as np

from neurotrace.attributions import make_attribution
from neurotrace.circuits import make_circuit
from neurotrace.config import Settings
from neurotrace.metrics import auroc
from neurotrace.types import AttrResult, Config


def _offset(name: str) -> int:
    return sum(ord(ch) for ch in name)


def run(config: Config) -> AttrResult:
    settings = Settings(
        method=config.method,
        circuit=config.circuit,
        labels=config.labels,
        samples=config.samples,
        seed=config.seed,
        backend=config.backend,
    )

    # Data + labels are method-independent (same inputs for every method).
    data_rng = settings.rng(0xDA7A, _offset(config.circuit))
    circuit = make_circuit(config.circuit, data_rng, config.samples)
    net = circuit.net

    if config.backend == "torch" and config.method == "gradient":
        from neurotrace.torch_check import gradient_scores_torch

        scores = gradient_scores_torch(net, circuit.X)
    else:
        method_rng = settings.rng(0x5EED, _offset(config.method))
        scores = make_attribution(config.method)(net, circuit.X, method_rng)

    members = circuit.members
    if config.labels == "scrambled":
        label_rng = settings.rng(0x5C4A, _offset(config.circuit))
        members = members[label_rng.permutation(len(members))]

    return AttrResult(
        method=config.method,
        circuit=config.circuit,
        seed=config.seed,
        scores=np.asarray(scores, dtype=float),
        members=members,
        auroc=auroc(scores, members),
    )


def run_settings(settings: Settings) -> AttrResult:
    return run(settings.to_config())
