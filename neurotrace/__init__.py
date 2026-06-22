"""NeuroTrace: a causal-tracing benchmark for neural-network interpretability.

Every network is *compiled* -- its weights are set by hand so the ground-truth
circuit (the exact set of hidden units the output causally depends on) is known.
Attribution methods are then scored on how well they recover that circuit. Causal
activation patching stays faithful across regimes; the cheap proxies each break in a
characteristic way -- correlational attribution under input confounding, gradient
saliency under activation saturation -- and each failure is proven by a control that
toggles its cause off.
"""

from __future__ import annotations

# Pin BLAS to a single thread *before* numpy is imported. The benchmark is many tiny
# matrix ops (small forward passes and per-unit interventions over a few hundred
# samples, repeated across seeds); with multi-threaded BLAS the per-call thread-pool
# overhead dominates and contention is non-deterministic, which would make CI flaky
# and slow. One thread is both faster here and fully reproducible. setdefault so an
# explicit env wins.
import os as _os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

from neurotrace.attributions import ATTRIBUTIONS, CAUSAL, PROXY, make_attribution
from neurotrace.circuits import CIRCUITS, make_circuit
from neurotrace.config import Settings
from neurotrace.metrics import auroc
from neurotrace.net import Net
from neurotrace.runner import run, run_settings
from neurotrace.types import AttrResult, Circuit, Config

__version__ = "0.1.0"

__all__ = [
    "Settings",
    "Net",
    "Circuit",
    "Config",
    "AttrResult",
    "make_circuit",
    "CIRCUITS",
    "make_attribution",
    "ATTRIBUTIONS",
    "CAUSAL",
    "PROXY",
    "run",
    "run_settings",
    "auroc",
]
