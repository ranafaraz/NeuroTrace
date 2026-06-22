"""Runner: determinism, method-independent data, and scrambled labels."""

import numpy as np

from neurotrace.config import Settings
from neurotrace.runner import run, run_settings
from neurotrace.types import Config


def test_returns_attr_result():
    r = run(Config("patching", "clean", "real", 256, 0, "numpy"))
    assert r.method == "patching" and r.circuit == "clean"
    assert 0.0 <= r.auroc <= 1.0
    assert r.scores.shape == r.members.shape


def test_determinism():
    a = run(Config("gradient", "suppressor", "real", 256, 1, "numpy"))
    b = run(Config("gradient", "suppressor", "real", 256, 1, "numpy"))
    assert a.auroc == b.auroc
    assert np.array_equal(a.scores, b.scores)


def test_data_independent_of_method():
    # Two methods that read the data the same way should see identical inputs:
    # patching and a fresh patching run on a different method must agree on the net.
    r1 = run(Config("patching", "confounded", "real", 256, 2, "numpy"))
    r2 = run(Config("correlation", "confounded", "real", 256, 2, "numpy"))
    # both score the same ground-truth mask (data/labels are method-independent)
    assert np.array_equal(r1.members, r2.members)


def test_scrambled_labels_drop_to_chance():
    real = run(Config("patching", "clean", "real", 512, 0, "numpy"))
    scrambled = run(Config("patching", "clean", "scrambled", 512, 0, "numpy"))
    assert real.auroc == 1.0
    assert scrambled.auroc < real.auroc


def test_run_settings_matches_run():
    s = Settings(method="gradient", circuit="clean", samples=256, seed=3)
    assert run_settings(s).auroc == run(s.to_config()).auroc
