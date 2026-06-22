# Design decisions

What I built, and why each choice is the way it is.

## Compile the network instead of training it
The whole value of the benchmark is a **trustworthy ground truth**. A trained network's
"circuit" is itself a research question; a compiled one is exact — the causal features
are precisely the ones with a nonzero readout path. This removes training noise and
makes every number reproducible across machines and Python versions.

## Score over input features, with a linear readout
A linear readout (`y = v·φ(Wx+b)`) keeps two things exact: activation patching becomes a
finite difference with no sampling, and the gradient is analytic. Attributing over input
features (rather than hidden units) lets both decoys live in one consistent frame, and it
matches how saliency/attribution is usually reported (per input feature).

## Two decoys, two failures, one control
The bar I set: each effect must be a *dissociation*, proven by a control that toggles its
cause off — not just one method beating another.
- **Confounding** breaks `correlation` (statistical, ignores the mechanism). Control:
  `clean` removes the correlation → correlation recovers to 1.0.
- **Suppression/saturation** breaks `gradient` (local, first-order). Control: `clean`
  removes the cancelling gates → gradient recovers to 1.0.
- Crucially, each proxy is **fine on the other regime** (correlation on `suppressor`,
  gradient on `confounded`), so the collapse is the decoy, not the method failing
  generally. Activation patching and integrated gradients — both finite-effect measures —
  stay at 1.0 throughout.

This mirrors the canonical interpretability story: integrated gradients was introduced
precisely to fix gradient saturation, and causal patching is the gold standard against
correlational explanations. NeuroTrace makes both statements *measurable*.

## AUROC as the metric
Threshold-free, in `[0,1]`, chance at `0.5`. It reads the whole ranking (not a single
top-k cut), so a method that "almost" ranks the decoy above the circuit is penalised
proportionally. Implemented from the Mann–Whitney U statistic with average ranks for
ties — important, because the fooled-but-cut features tie at exactly 0.

## Determinism and BLAS pinning
Every random draw comes from `np.random.default_rng` seeded by a fixed salt + offsets —
never `hash()` or the clock — so the gate can use tight thresholds without flaking. BLAS
threads are pinned to 1 before numpy imports (`__init__`, CI env, `conftest`): the work
is many tiny matrix ops where thread contention is slower and non-deterministic.

## numpy-only core, torch as an optional cross-check
The benchmark must run offline with no downloads, so numpy is the only runtime
dependency. PyTorch is an optional `[torch]` extra that recomputes the gradient saliency
with autograd and asserts it matches the hand-derived Jacobian — evidence the analytic
math is right, without putting torch on the default path.

## Tune the experiment, not the method
The attribution methods are textbook implementations. Only the **decoy strengths**
(confounder correlation, gate gains, suppressor readout weight) are tuned — to make the
failure visible and the margins comfortable — never the methods, which would defeat the
purpose. The collapse lands at a clean 0.75 with ~0.25 of headroom to the gate
thresholds.
