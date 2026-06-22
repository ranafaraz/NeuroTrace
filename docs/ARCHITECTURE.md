# Architecture

NeuroTrace measures whether an attribution method recovers a neural network's circuit
when the circuit is **known by construction**. Nothing is trained; the network's weights
are compiled so the ground truth is exact, and the benchmark scores each method by the
AUROC of separating the causal features from the rest.

## Pipeline

```
Settings (env + salted RNG)
        │
        ▼
make_circuit(name) ──► Circuit{ Net (compiled), X (dataset), members (ground truth) }
        │
        ▼
make_attribution(method)(net, X) ──► per-feature importance scores
        │
        ▼
auroc(scores, members) ──► AttrResult.auroc
        │
        ▼
evals.harness (mean over seeds) ──► RESULTS.md     evals.gate ──► PASS/FAIL
```

## Modules

| Module | Responsibility |
|---|---|
| `neurotrace/net.py` | `Net`: a compiled `y = v·φ(Wx+b)` network with per-unit nonlinearities (ReLU / linear / steep gate), the analytic Jacobian `dy/dz = v·φ'(z)`, and the readout cut (`v == 0` ⇒ not in the circuit). |
| `neurotrace/circuits/` | Builds the three regimes: hand-wired units + a dataset + the ground-truth feature mask. `clean` is the control; `confounded` and `suppressor` plant one decoy each. |
| `neurotrace/attributions/` | The methods, each `(net, X, rng) → per-feature scores`: `random`, `correlation`, `gradient`, `integrated_gradients`, `patching`. |
| `neurotrace/metrics.py` | `auroc` via the Mann–Whitney U statistic with average-rank tie handling (no scipy/sklearn). |
| `neurotrace/runner.py` | Builds the circuit, runs a method, scores it; data + labels are method-independent for a fair comparison. |
| `neurotrace/config.py` | `Settings` (env-driven) and the single salted RNG factory. |
| `neurotrace/cli.py` | `attribute`, `compare`, `circuits`, `eval`. ASCII-only output. |
| `neurotrace/torch_check.py` | Optional: recompute gradient saliency with torch autograd to validate the numpy Jacobian. |
| `evals/` | `metrics` (aggregate over seeds), `harness` (writes `RESULTS.md`), `gate` (asserts the dissociation). |

## The attribution target: input features

Attributions are scored over **input features**, with the ground truth being the
features the output causally depends on. This makes both decoys expressible in one
consistent frame:

- a **confounder** feature feeds *nothing* (`v = 0` on its unit) but its input is
  correlated with a causal signal → high `correlation`, zero gradient/patching;
- a **suppressor** feature feeds two opposite-sign, near-cancelling steep gates → large
  *local* gradient (`≈ W·(g_hi − g_lo)/4` near the origin) but ~zero finite effect → high
  `gradient`, near-zero patching/integrated-gradients.

Because the readout is linear in the hidden activations, patching a feature to its
baseline is an exact finite difference (no re-training, no sampling noise), and the
gradient is analytic — both are cross-checked against PyTorch autograd and finite
differences in the tests.

## The collapse signature

A clean collapse to **0.75** is not a coincidence: with 4 causal features and 8
non-causal ones, two decoys ranked above *all* the causal features give
`(2·0 + 6·1)/8 = 0.75` per causal feature. So `0.75` means "both decoys outranked the
whole real circuit" — the strongest possible form of being fooled, short of inversion.
