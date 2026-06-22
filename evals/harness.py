"""Run the full offline benchmark and write ``evals/RESULTS.md``.

Every attribution method is scored on every circuit by the AUROC of recovering the
known ground-truth circuit, averaged over seeds. The result is a two-effect
dissociation:

1. **Confounding** -- on ``confounded`` a non-causal feature is correlated with the
   output; correlation-based attribution falls toward chance while the finite-effect
   methods are untouched. The ``clean`` control (same circuit, correlation removed)
   shows correlation recover.
2. **Suppression** -- on ``suppressor`` a non-causal feature has a large local gradient
   but ~zero net effect; gradient saliency falls toward chance while the finite-effect
   methods are untouched. The ``clean`` control (cancelling gates removed) shows
   gradient recover.

Causal activation patching (and integrated gradients) stay near 1.0 across all three.
A scrambled-label run drops every method to chance, confirming the metric is honest.
"""

from __future__ import annotations

import io
from pathlib import Path

from evals.metrics import mean_auroc, std_auroc
from neurotrace.attributions import ATTRIBUTIONS, CAUSAL, PROXY
from neurotrace.circuits import CIRCUITS

SEEDS = 16
SAMPLES = 512

RESULTS_PATH = Path(__file__).resolve().parent / "RESULTS.md"


def compute() -> dict:
    matrix: dict[str, dict[str, dict[str, float]]] = {}
    for method in ATTRIBUTIONS:
        matrix[method] = {}
        for circuit in CIRCUITS:
            matrix[method][circuit] = {
                "mean": mean_auroc(method, circuit, SAMPLES, SEEDS),
                "std": std_auroc(method, circuit, SAMPLES, SEEDS),
            }
    # Scrambled-label null: shuffle the ground truth -> every method should hit chance.
    null = {
        method: sum(
            mean_auroc(method, circuit, SAMPLES, SEEDS, labels="scrambled")
            for circuit in CIRCUITS
        ) / len(CIRCUITS)
        for method in ATTRIBUTIONS
    }
    return {"matrix": matrix, "null": null, "meta": {"seeds": SEEDS, "samples": SAMPLES}}


def _family(method: str) -> str:
    if method in CAUSAL:
        return "causal"
    if method in PROXY:
        return "proxy"
    return "baseline"


def _render(results: dict) -> str:
    out = io.StringIO()
    w = out.write
    m = results["meta"]
    mat = results["matrix"]
    w("# NeuroTrace — offline benchmark results\n\n")
    w(f"Seeds: **{m['seeds']}** · samples/circuit: **{m['samples']}** · each cell is the "
      "mean AUROC of recovering the known ground-truth circuit (1.0 = perfect, 0.5 = "
      "chance). No API keys, no downloads.\n\n")

    w("## AUROC by method and circuit\n\n")
    w("| method | family | clean (control) | confounded | suppressor |\n")
    w("|---|---|--:|--:|--:|\n")
    for method in ATTRIBUTIONS:
        r = mat[method]
        w(f"| {method} | {_family(method)} | {r['clean']['mean']:.3f} | "
          f"{r['confounded']['mean']:.3f} | {r['suppressor']['mean']:.3f} |\n")
    w("\n")

    corr_clean = mat["correlation"]["clean"]["mean"]
    corr_conf = mat["correlation"]["confounded"]["mean"]
    grad_clean = mat["gradient"]["clean"]["mean"]
    grad_supp = mat["gradient"]["suppressor"]["mean"]
    patch_conf = mat["patching"]["confounded"]["mean"]
    patch_supp = mat["patching"]["suppressor"]["mean"]

    w("## Effect 1 — confounding breaks correlation, not causation\n\n")
    w(f"On `confounded`, a non-causal feature is correlated with the output. "
      f"Correlation-based attribution falls from **{corr_clean:.3f}** (clean control) to "
      f"**{corr_conf:.3f}**, while activation patching stays at **{patch_conf:.3f}** — it "
      "reads the finite causal effect, which the decoy does not have.\n\n")

    w("## Effect 2 — saturation breaks gradients, not causation\n\n")
    w(f"On `suppressor`, a non-causal feature has a large *local* gradient but ~zero net "
      f"effect (two near-cancelling steep gates). Gradient saliency falls from "
      f"**{grad_clean:.3f}** (clean control) to **{grad_supp:.3f}**, while activation "
      f"patching stays at **{patch_supp:.3f}**. Integrated gradients — the path-integrated "
      "correction to plain gradients — recovers too.\n\n")

    w("## Scrambled-label null (sanity)\n\n")
    w("Shuffle the ground-truth labels and every method collapses to chance, so the "
      "AUROC above is not an artefact of the metric.\n\n")
    w("| method | null AUROC |\n|---|--:|\n")
    for method in ATTRIBUTIONS:
        w(f"| {method} | {results['null'][method]:.3f} |\n")
    w("\n> Reproduce: `python -m evals.harness` (writes this file), "
      "`python -m evals.gate` (asserts the dissociation).\n")
    return out.getvalue()


def main() -> None:
    results = compute()
    RESULTS_PATH.write_text(_render(results), encoding="utf-8")
    print(f"wrote {RESULTS_PATH}")
    # ASCII-only console summary (Windows cp1252 safe).
    mat = results["matrix"]
    print(f"{'method':22s}{'clean':>9s}{'confounded':>12s}{'suppressor':>12s}")
    for method in ATTRIBUTIONS:
        r = mat[method]
        print(f"{method:22s}{r['clean']['mean']:9.3f}"
              f"{r['confounded']['mean']:12.3f}{r['suppressor']['mean']:12.3f}")


if __name__ == "__main__":
    main()
