# NeuroTrace — agent guide (AGENTS.md mirror of CLAUDE.md)

Causal-tracing benchmark for neural-network interpretability. Compiled networks with a
**known** ground-truth circuit; attribution methods are scored by AUROC of recovering
it. Thesis: activation patching (causal) recovers the circuit where the cheap proxies
each get fooled — `correlation` by a confounder, `gradient` by a saturated suppressor —
each failure proven by a `clean` control that removes the decoy.

> `AGENTS.md` mirrors this file for non-Claude tools — **edit both together**.

## Commit policy (hard rule)
Author = **Rana Faraz only**. **Never** add a `Co-Authored-By: Claude` trailer or any
AI/assistant branding to commit messages. Keep history tidy and incremental.

## What must stay true (don't regress)
- **Offline & deterministic.** numpy is the only runtime dep. Every draw comes from
  `Settings.rng` (salted `np.random.default_rng`), never `hash()`/clock — so CI
  reproduces `evals/RESULTS.md` bit-for-bit on Python 3.10–3.12.
- **Compiled, not trained.** Ground truth = features with a nonzero readout path. If you
  touch `circuits/`, keep the ground truth exact.
- **BLAS pinned to 1 thread** before numpy imports (`neurotrace/__init__.py`, CI `env:`,
  `tests/conftest.py`). Never remove.
- **Tune the experiment, not the method.** The attribution methods are textbook; only
  decoy strengths (`RHO`, `GATE_GAIN_HI/LO`, `SUPP_WEIGHT` in `circuits/base.py`) are
  tuned. Don't tweak a method to clear the gate.
- **The dissociation must hold:** correlation collapses on `confounded` only, gradient on
  `suppressor` only, patching + integrated_gradients stay ~1.0 everywhere, random + the
  scrambled-label null sit at chance. `python -m evals.gate` asserts all of this.

## Layout
`neurotrace/` — `net` (compiled `y=v·φ(Wx+b)` + analytic Jacobian), `circuits/`
(clean/confounded/suppressor builders + ground truth), `attributions/`
(random·correlation·gradient·integrated_gradients·patching), `metrics` (AUROC),
`runner`, `config` (Settings+SALT rng), `cli`, `torch_check` (optional). `evals/`
(metrics·harness·gate). `tests/` (48 + 1 torch skip). `examples/run_attribution.py`.

## Run (offline)
```
pip install -e ".[dev]"
pytest -q                  # 48 pass (+1 skipped without the [torch] extra)
ruff check .
python -m evals.harness    # writes evals/RESULTS.md
python -m evals.gate       # asserts the dissociation (CI gate)
neurotrace compare --circuit suppressor
```
Backend matrix (env): `NEUROTRACE_METHOD` random|correlation|gradient|integrated_gradients|patching ·
`NEUROTRACE_CIRCUIT` clean|confounded|suppressor · `NEUROTRACE_LABELS` real|scrambled ·
`NEUROTRACE_SAMPLES` (512) · `NEUROTRACE_SEED` (0) · `NEUROTRACE_BACKEND` numpy|torch
(optional `[torch]` cross-check of gradient saliency vs autograd; importorskip in tests).

## Env notes
Windows 11, PowerShell + Bash. venv at `.venv/Scripts/python.exe` (`python -m venv .venv`).
Windows console is cp1252 — CLI prints ASCII; the harness writes UTF-8 `RESULTS.md`.
`gh` authed as `ranafaraz`.
