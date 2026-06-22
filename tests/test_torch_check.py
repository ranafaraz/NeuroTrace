"""Optional cross-check: numpy gradient saliency matches PyTorch autograd.

Skipped unless the ``[torch]`` extra is installed; never runs on the default offline
path, so CI stays green with no extra downloads.
"""

import numpy as np
import pytest

from neurotrace.attributions import make_attribution
from neurotrace.circuits import make_circuit
from neurotrace.config import Settings

pytest.importorskip("torch")

from neurotrace.torch_check import gradient_scores_torch  # noqa: E402


@pytest.mark.parametrize("circuit", ["clean", "confounded", "suppressor"])
def test_numpy_gradient_matches_torch(circuit):
    c = make_circuit(circuit, Settings(seed=0).rng(1), 256)
    numpy_scores = make_attribution("gradient")(c.net, c.X, Settings(seed=0).rng(2))
    torch_scores = gradient_scores_torch(c.net, c.X)
    assert np.allclose(numpy_scores, torch_scores, atol=1e-8)
