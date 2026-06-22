"""Compiled networks with a known causal ground truth over the *input features*.

Each circuit hand-wires a one-hidden-layer :class:`~neurotrace.net.Net` so that exactly
the **causal features** drive the scalar output, and pairs it with a dataset. An
attribution method is then graded on whether its per-feature importance ranks those
causal features above the rest (see :mod:`neurotrace.metrics`).

Three regimes plant a different *non-causal* feature that masquerades as important to
a different cheap attribution method -- the whole point of the benchmark:

* ``clean``      -- nothing planted; every method should recover the circuit.
* ``confounded`` -- two non-causal features are statistically **correlated** with the
  output (their input tracks a causal signal but they feed nothing). They fool
  correlation-based attribution, which cannot tell correlation from causation.
* ``suppressor`` -- two non-causal features feed a pair of steep, near-cancelling
  gates: their **local gradient is large** while their net causal effect is ~0. They
  fool gradient saliency, which reads the local slope rather than the finite effect.

Causal activation patching (corrupt a feature, measure the output change) and
integrated gradients (the path-integrated slope) both read the *finite* effect, so
they ignore both decoys. ``clean`` is the control: it is exactly ``confounded`` with
the correlation removed and ``suppressor`` with the cancelling gates removed, so each
fooled method recovers there -- proving the failure comes from the planted decoy.
"""

from __future__ import annotations

import numpy as np

from neurotrace.net import GATE, RELU, Net
from neurotrace.types import Circuit

# --- feature layout (the attribution targets) -------------------------------------
CAUSAL = (0, 1, 2, 3)       # the ground-truth circuit: these features drive the output
CONFOUNDER = (4, 5)         # non-causal; correlated with the output in `confounded`
SUPPRESSOR = (6, 7)         # non-causal; large local gradient in `suppressor`
DEAD = (8, 9, 10, 11)       # non-causal; independent noise in every regime
D_IN = 12

V_CIRCUIT = (1.0, 1.3, 0.8, 1.1)  # readout weights for the causal features (varied)

# --- decoy strengths (tuned so each fooled method clearly collapses) --------------
# The confounder tracks the aggregate causal signal (so it correlates with the output
# more strongly than any single causal feature does) -> it outranks them for
# correlation-based attribution.
RHO = 0.98           # correlation between a confounder feature and the causal signal
# The two gates are steep and almost cancel: a large local slope near the origin
# (~ W*(g_hi - g_lo)/4) but a tiny finite effect, so they outrank causal features for
# gradient saliency while staying near the bottom for the finite-effect methods.
GATE_GAIN_HI = 12.0  # steep gate
GATE_GAIN_LO = 8.0   # slightly less steep gate
SUPP_WEIGHT = 10.0   # readout magnitude of each gate

REGIMES = ("clean", "confounded", "suppressor")

FEATURE_KIND: dict[int, str] = {
    **{f: "causal" for f in CAUSAL},
    **{f: "confounder" for f in CONFOUNDER},
    **{f: "suppressor" for f in SUPPRESSOR},
    **{f: "dead" for f in DEAD},
}


def _units(regime: str) -> list[tuple[int, str, float, float]]:
    """Hidden-unit spec: (feature_read, activation, gain, readout_weight)."""
    units: list[tuple[int, str, float, float]] = []
    for k, f in enumerate(CAUSAL):
        units.append((f, RELU, 1.0, V_CIRCUIT[k]))
    for f in CONFOUNDER:
        units.append((f, RELU, 1.0, 0.0))  # present but cut from the output (v == 0)
    for f in SUPPRESSOR:
        if regime == "suppressor":
            # Two steep gates with opposite sign that almost cancel: net causal effect
            # ~0, but the local gradient near the origin is ~ W*(g_hi - g_lo)/4.
            units.append((f, GATE, GATE_GAIN_HI, +SUPP_WEIGHT))
            units.append((f, GATE, GATE_GAIN_LO, -SUPP_WEIGHT))
        else:
            units.append((f, RELU, 1.0, 0.0))
    for f in DEAD:
        units.append((f, RELU, 1.0, 0.0))
    return units


def _assemble(units: list[tuple[int, str, float, float]]) -> Net:
    h = len(units)
    W = np.zeros((h, D_IN))
    b = np.zeros(h)
    v = np.zeros(h)
    gain = np.ones(h)
    kinds: list[str] = []
    for i, (feat, kind, g, vi) in enumerate(units):
        W[i, feat] = 1.0  # each hidden unit reads exactly one feature
        kinds.append(kind)
        gain[i] = g
        v[i] = vi
    return Net(W=W, b=b, v=v, c=0.0, kinds=tuple(kinds), gain=gain)


def _sample_X(regime: str, rng: np.random.Generator, n: int) -> np.ndarray:
    X = rng.standard_normal((n, D_IN))
    if regime == "confounded":
        rho2 = float(np.sqrt(1.0 - RHO * RHO))
        # Common-cause signal: the aggregate of the causal features. A confounder that
        # tracks it correlates with the output more strongly than any single causal
        # feature, so correlation-based attribution ranks the confounders at the top.
        agg = X[:, list(CAUSAL)].sum(axis=1)
        agg = (agg - agg.mean()) / (agg.std() + 1e-12)
        for f in CONFOUNDER:
            X[:, f] = RHO * agg + rho2 * rng.standard_normal(n)
    return X


def members_mask() -> np.ndarray:
    mask = np.zeros(D_IN, dtype=bool)
    for f in CAUSAL:
        mask[f] = True
    return mask


def build_circuit(name: str, rng: np.random.Generator, n_samples: int) -> Circuit:
    if name not in REGIMES:
        raise ValueError(f"unknown circuit {name!r}; choose from {REGIMES}")
    net = _assemble(_units(name))
    X = _sample_X(name, rng, n_samples)
    kinds = tuple(FEATURE_KIND[f] for f in range(D_IN))
    return Circuit(name=name, net=net, X=X, members=members_mask(), kinds=kinds)
