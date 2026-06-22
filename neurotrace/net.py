"""A small, *compiled* one-hidden-layer network with a known ground-truth circuit.

The network is never trained -- its weights are set by hand so we know exactly which
hidden units the scalar output causally depends on (the units with a nonzero readout
weight). That makes it a ground truth: an attribution method is correct iff its
per-unit importance ranks those units above the rest.

Computation::

    z = X @ W.T + b           # pre-activations           (n_samples, n_units)
    h = phi(z)                # activations (per-unit phi) (n_samples, n_units)
    y = h @ v + c             # scalar output             (n_samples,)

The readout is linear in ``h``, so any intervention on unit *i* moves the output by
exactly ``v_i * delta_h_i`` -- which keeps ablation and activation patching exact (no
re-running needed) and makes the gradient ``dy/dz_i = v_i * phi'(z_i)`` analytic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Per-unit nonlinearities. ``gate`` is a steep logistic used to build *saturated*
# units: on the data it sits in its flat tail (local gradient ~ 0) yet still drives
# the output, which is exactly where gradient saliency fails and causal tracing does
# not.
RELU = "relu"
LINEAR = "linear"
GATE = "gate"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass
class Net:
    W: np.ndarray  # (n_units, d_in)
    b: np.ndarray  # (n_units,)
    v: np.ndarray  # (n_units,)  readout weights; nonzero == in the circuit
    c: float
    kinds: tuple[str, ...]  # per-unit nonlinearity
    gain: np.ndarray  # (n_units,) steepness for GATE units (1.0 otherwise)

    @property
    def n_units(self) -> int:
        return int(self.W.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.W.shape[1])

    # --- forward pass -----------------------------------------------------------
    def pre(self, X: np.ndarray) -> np.ndarray:
        """Pre-activations z (n_samples, n_units)."""
        return X @ self.W.T + self.b

    def _phi(self, z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        for j, k in enumerate(self.kinds):
            zj = z[:, j]
            if k == RELU:
                out[:, j] = np.maximum(0.0, zj)
            elif k == LINEAR:
                out[:, j] = zj
            elif k == GATE:
                out[:, j] = _sigmoid(self.gain[j] * zj)
            else:  # pragma: no cover - guarded by builders
                raise ValueError(f"unknown activation {k!r}")
        return out

    def _phi_prime(self, z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        for j, k in enumerate(self.kinds):
            zj = z[:, j]
            if k == RELU:
                out[:, j] = (zj > 0.0).astype(float)
            elif k == LINEAR:
                out[:, j] = 1.0
            elif k == GATE:
                s = _sigmoid(self.gain[j] * zj)
                out[:, j] = self.gain[j] * s * (1.0 - s)
            else:  # pragma: no cover
                raise ValueError(f"unknown activation {k!r}")
        return out

    def activations(self, X: np.ndarray) -> np.ndarray:
        """Hidden activations h (n_samples, n_units)."""
        return self._phi(self.pre(X))

    def output(self, X: np.ndarray) -> np.ndarray:
        """Scalar output y (n_samples,)."""
        return self.activations(X) @ self.v + self.c

    # --- quantities the attribution methods build on ----------------------------
    def grad_output_wrt_pre(self, X: np.ndarray) -> np.ndarray:
        """Jacobian dy/dz_i = v_i * phi'(z_i), shape (n_samples, n_units)."""
        return self._phi_prime(self.pre(X)) * self.v

    def grad_at_pre(self, z: np.ndarray) -> np.ndarray:
        """dy/dz evaluated at supplied pre-activations z (for integrated gradients)."""
        return self._phi_prime(z) * self.v

    def reference_activations(self) -> np.ndarray:
        """Activations at the corrupted reference input (all-zeros), shape (n_units,)."""
        ref = np.zeros((1, self.d_in))
        return self.activations(ref)[0]

    @property
    def ground_truth(self) -> np.ndarray:
        """Boolean mask of units the output causally depends on (nonzero readout)."""
        return self.v != 0.0
