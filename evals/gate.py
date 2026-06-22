"""Quality gate: fail CI unless the two-effect dissociation actually holds.

The gate asserts the *shape* of the result, not a single lucky number:

* every real method recovers the circuit on the ``clean`` control;
* correlation collapses under confounding and *not* under suppression;
* gradient collapses under suppression and *not* under confounding;
* the causal methods (activation patching, integrated gradients) stay faithful on
  every circuit and beat each fooled proxy on the circuit it falls for;
* the random baseline and the scrambled-label null sit at chance.

Thresholds sit well inside the measured margins (collapses land near 0.75, robust
cells near 1.0); `np.random.default_rng` is stable across platforms and Python
versions, so the numbers are identical on CI.
"""

from __future__ import annotations

import sys

from evals.harness import compute
from neurotrace.attributions import CAUSAL

ROBUST_MIN = 0.95     # a faithful method recovers the circuit
COLLAPSE_MAX = 0.85   # a fooled proxy falls clearly below recovery
DISSOC_MARGIN = 0.10  # clean control exceeds the collapsed cell by this much
GAP_MARGIN = 0.10     # a causal method beats the fooled proxy by this much at failure
CHANCE_MAX = 0.65     # baseline / null sit near chance


def _check(checks: list[tuple[bool, str]], ok: bool, msg: str) -> None:
    checks.append((ok, msg))


def run_checks() -> list[tuple[bool, str]]:
    r = compute()
    mat = r["matrix"]
    null = r["null"]
    checks: list[tuple[bool, str]] = []

    def cell(method: str, circuit: str) -> float:
        return mat[method][circuit]["mean"]

    real_methods = [m for m in mat if m != "random"]

    # ---- control: every real method recovers on the clean circuit ----
    for m in real_methods:
        v = cell(m, "clean")
        _check(checks, v >= ROBUST_MIN, f"clean: {m} recovers ({v:.3f} >= {ROBUST_MIN})")

    # ---- Effect 1: confounding breaks correlation only ----
    cc, cf = cell("correlation", "clean"), cell("correlation", "confounded")
    _check(checks, cf <= COLLAPSE_MAX,
           f"confounded: correlation collapses ({cf:.3f} <= {COLLAPSE_MAX})")
    _check(checks, cc - cf >= DISSOC_MARGIN,
           f"correlation: clean {cc:.3f} - confounded {cf:.3f} >= {DISSOC_MARGIN}")
    cs = cell("correlation", "suppressor")
    _check(checks, cs >= ROBUST_MIN,
           f"suppressor: correlation unaffected ({cs:.3f} >= {ROBUST_MIN})")

    # ---- Effect 2: suppression breaks gradient only ----
    gc, gs = cell("gradient", "clean"), cell("gradient", "suppressor")
    _check(checks, gs <= COLLAPSE_MAX,
           f"suppressor: gradient collapses ({gs:.3f} <= {COLLAPSE_MAX})")
    _check(checks, gc - gs >= DISSOC_MARGIN,
           f"gradient: clean {gc:.3f} - suppressor {gs:.3f} >= {DISSOC_MARGIN}")
    gf = cell("gradient", "confounded")
    _check(checks, gf >= ROBUST_MIN,
           f"confounded: gradient unaffected ({gf:.3f} >= {ROBUST_MIN})")

    # ---- causal methods stay faithful everywhere and beat the fooled proxy ----
    for m in sorted(CAUSAL):
        for circuit in ("clean", "confounded", "suppressor"):
            v = cell(m, circuit)
            _check(checks, v >= ROBUST_MIN,
                   f"{circuit}: {m} faithful ({v:.3f} >= {ROBUST_MIN})")
        _check(checks, cell(m, "confounded") - cf >= GAP_MARGIN,
               f"{m} beats correlation on confounded "
               f"({cell(m, 'confounded'):.3f} - {cf:.3f} >= {GAP_MARGIN})")
        _check(checks, cell(m, "suppressor") - gs >= GAP_MARGIN,
               f"{m} beats gradient on suppressor "
               f"({cell(m, 'suppressor'):.3f} - {gs:.3f} >= {GAP_MARGIN})")

    # ---- chance floors ----
    for circuit in ("clean", "confounded", "suppressor"):
        v = cell("random", circuit)
        _check(checks, v <= CHANCE_MAX, f"{circuit}: random at chance ({v:.3f} <= {CHANCE_MAX})")
    for m in mat:
        v = null[m]
        _check(checks, v <= CHANCE_MAX, f"scrambled null: {m} at chance ({v:.3f} <= {CHANCE_MAX})")

    return checks


def main() -> int:
    checks = run_checks()
    passed = 0
    for ok, msg in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
        passed += ok
    total = len(checks)
    print(f"\nGate: {passed}/{total} checks passed.")
    if passed == total:
        print("PASSED")
        return 0
    print("FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
