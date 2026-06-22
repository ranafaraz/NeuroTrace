"""Settings: env parsing and deterministic RNG streams."""

import numpy as np

from neurotrace.config import Settings, rng_from_seed


def test_from_env_defaults(monkeypatch):
    for var in ("NEUROTRACE_METHOD", "NEUROTRACE_CIRCUIT", "NEUROTRACE_LABELS",
                "NEUROTRACE_SAMPLES", "NEUROTRACE_SEED", "NEUROTRACE_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.method == "patching" and s.circuit == "clean" and s.labels == "real"
    assert s.samples == 512 and s.seed == 0 and s.backend == "numpy"


def test_from_env_overrides(monkeypatch):
    monkeypatch.setenv("NEUROTRACE_METHOD", "GRADIENT")
    monkeypatch.setenv("NEUROTRACE_CIRCUIT", "Suppressor")
    monkeypatch.setenv("NEUROTRACE_SEED", "7")
    s = Settings.from_env()
    assert s.method == "gradient" and s.circuit == "suppressor" and s.seed == 7


def test_rng_deterministic_and_offset_sensitive():
    a = Settings(seed=1).rng(10)
    b = Settings(seed=1).rng(10)
    c = Settings(seed=1).rng(11)
    assert np.array_equal(a.standard_normal(5), b.standard_normal(5))
    assert not np.array_equal(Settings(seed=1).rng(10).standard_normal(5),
                              c.standard_normal(5))


def test_seed_changes_stream():
    assert not np.array_equal(rng_from_seed(0, 1).standard_normal(5),
                              rng_from_seed(1, 1).standard_normal(5))
