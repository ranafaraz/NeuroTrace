"""The compiled network: forward shapes, the analytic Jacobian, and the readout cut."""

import numpy as np

from neurotrace.net import GATE, LINEAR, RELU, Net


def _toy_net() -> Net:
    # 3 units reading 3 features: relu (causal), linear (causal), gate (cut, v=0).
    W = np.eye(3)
    return Net(
        W=W,
        b=np.zeros(3),
        v=np.array([1.5, -2.0, 0.0]),
        c=0.5,
        kinds=(RELU, LINEAR, GATE),
        gain=np.array([1.0, 1.0, 5.0]),
    )


def test_forward_shapes_and_value():
    net = _toy_net()
    X = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    y = net.output(X)
    assert y.shape == (2,)
    # y = 1.5*relu(x0) - 2.0*x1 + 0*gate(x2) + 0.5
    assert np.allclose(y, [1.5 * 1.0 - 2.0 * 2.0 + 0.5, 1.5 * 0.0 - 2.0 * -2.0 + 0.5])


def test_ground_truth_is_nonzero_readout():
    net = _toy_net()
    assert net.ground_truth.tolist() == [True, True, False]


def test_grad_matches_finite_difference():
    net = _toy_net()
    rng = np.random.default_rng(1)
    X = rng.standard_normal((8, 3)) * 0.7  # keep gate away from exact 0 kinks
    analytic_pre = net.grad_output_wrt_pre(X)
    eps = 1e-6
    for j in range(3):
        Xp, Xm = X.copy(), X.copy()
        # perturb the pre-activation by perturbing the (identity-mapped) input feature
        Xp[:, j] += eps
        Xm[:, j] -= eps
        fd = (net.output(Xp) - net.output(Xm)) / (2 * eps)
        assert np.allclose(analytic_pre[:, j], fd, atol=1e-4)


def test_reference_activations_off_at_zero():
    net = _toy_net()
    ref = net.reference_activations()
    assert ref.shape == (3,)
    # relu(0)=0, linear(0)=0, sigmoid(0)=0.5
    assert np.allclose(ref, [0.0, 0.0, 0.5])
