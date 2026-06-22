"""Minimal example: watch the two-effect dissociation on three compiled circuits.

    python examples/run_attribution.py

Prints, for each circuit, the AUROC of every attribution method against the known
ground-truth circuit -- so you can see correlation collapse on `confounded`, gradient
collapse on `suppressor`, and activation patching stay faithful on both.
"""

from __future__ import annotations

from neurotrace.attributions import ATTRIBUTIONS
from neurotrace.circuits import CIRCUITS
from neurotrace.runner import run
from neurotrace.types import Config


def main() -> None:
    print(f"{'method':22s}" + "".join(f"{c:>13s}" for c in CIRCUITS))
    print("-" * (22 + 13 * len(CIRCUITS)))
    for method in ATTRIBUTIONS:
        cells = []
        for circuit in CIRCUITS:
            r = run(Config(method, circuit, "real", 512, 0, "numpy"))
            cells.append(f"{r.auroc:13.3f}")
        print(f"{method:22s}" + "".join(cells))
    print("\n* correlation drops on 'confounded', gradient drops on 'suppressor',")
    print("  while patching / integrated_gradients stay ~1.0 everywhere.")


if __name__ == "__main__":
    main()
