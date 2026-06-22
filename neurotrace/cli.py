"""Command-line interface. Prints ASCII only (Windows consoles are cp1252)."""

from __future__ import annotations

import argparse

from neurotrace.attributions import ATTRIBUTIONS, CAUSAL, PROXY
from neurotrace.circuits import CIRCUITS
from neurotrace.config import Settings
from neurotrace.runner import run
from neurotrace.types import Config


def _build_config(args: argparse.Namespace) -> Config:
    s = Settings.from_env()
    seed = getattr(args, "seed", None)
    samples = getattr(args, "samples", None)
    return Config(
        method=getattr(args, "method", None) or s.method,
        circuit=getattr(args, "circuit", None) or s.circuit,
        labels=getattr(args, "labels", None) or s.labels,
        samples=samples if samples is not None else s.samples,
        seed=seed if seed is not None else s.seed,
        backend=getattr(args, "backend", None) or s.backend,
    )


def _family(name: str) -> str:
    if name in CAUSAL:
        return "causal"
    if name in PROXY:
        return "proxy"
    return "baseline"


def _cmd_attribute(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    r = run(cfg)
    print(f"method   : {cfg.method}  ({_family(cfg.method)})")
    print(f"circuit  : {cfg.circuit}   labels={cfg.labels}  samples={cfg.samples}  seed={cfg.seed}")
    print(f"auroc    : {r.auroc:.4f}   (1.0 = circuit fully recovered, 0.5 = chance)")
    order = sorted(range(len(r.scores)), key=lambda i: r.scores[i], reverse=True)
    ranked = " ".join(f"f{i}{'*' if r.members[i] else ''}={r.scores[i]:.3f}" for i in order)
    print(f"features : {ranked}")
    print("           (* = ground-truth circuit feature)")


def _cmd_compare(args: argparse.Namespace) -> None:
    print(f"circuit {args.circuit}  samples={args.samples}  seed={args.seed}  "
          f"labels={args.labels}")
    print(f"{'method':22s} {'family':10s} {'auroc':>8s}")
    print("-" * 42)
    for name in ATTRIBUTIONS:
        cfg = Config(name, args.circuit, args.labels, args.samples, args.seed, "numpy")
        r = run(cfg)
        print(f"{name:22s} {_family(name):10s} {r.auroc:8.4f}")


def _cmd_circuits(_args: argparse.Namespace) -> None:
    blurbs = {
        "clean": "control: nothing planted; every method should recover the circuit",
        "confounded": "non-causal feature correlated with output (fools correlation)",
        "suppressor": "non-causal feature with big local gradient (fools gradient)",
    }
    print(f"{'circuit':12s} description")
    print("-" * 74)
    for name in CIRCUITS:
        print(f"{name:12s} {blurbs.get(name, '')}")


def _cmd_eval(_args: argparse.Namespace) -> None:
    from evals.harness import main as harness_main

    harness_main()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="neurotrace", description="Causal-tracing benchmark.")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("attribute", help="run one method on one circuit")
    pa.add_argument("--method", choices=list(ATTRIBUTIONS))
    pa.add_argument("--circuit", choices=list(CIRCUITS))
    pa.add_argument("--labels", choices=["real", "scrambled"])
    pa.add_argument("--samples", type=int)
    pa.add_argument("--seed", type=int)
    pa.add_argument("--backend", choices=["numpy", "torch"])
    pa.set_defaults(func=_cmd_attribute)

    pc = sub.add_parser("compare", help="compare all methods on a circuit")
    pc.add_argument("--circuit", default="confounded", choices=list(CIRCUITS))
    pc.add_argument("--labels", default="real", choices=["real", "scrambled"])
    pc.add_argument("--samples", type=int, default=512)
    pc.add_argument("--seed", type=int, default=0)
    pc.set_defaults(func=_cmd_compare)

    pl = sub.add_parser("circuits", help="list the circuit regimes")
    pl.set_defaults(func=_cmd_circuits)

    pe = sub.add_parser("eval", help="run the full offline benchmark + write RESULTS.md")
    pe.set_defaults(func=_cmd_eval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
