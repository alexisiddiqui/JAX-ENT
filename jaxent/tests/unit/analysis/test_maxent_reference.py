import numpy as np
import pytest
from scipy.special import logsumexp

from jaxent.src.analysis.maxent_reference import joint_feasibility_margin, maxent_reference, nested_levels


def _indicators(seed=0, k=3, n=200, p=0.3):
    rng = np.random.default_rng(seed)
    return (rng.random((k, n)) < p).astype(float), rng


def test_maxent_meets_targets_and_is_exponential_family():
    O, _ = _indicators()
    t = np.array([0.1, 0.05, 0.2])
    ref = maxent_reference(O, t)
    assert ref.success and ref.max_abs_err < 1e-8
    np.testing.assert_allclose(ref.p0.sum(), 1.0, atol=1e-12)
    z = -np.log(O.shape[1]) + ref.lam @ O
    np.testing.assert_allclose(ref.log_p0, z - logsumexp(z), atol=1e-12)


def test_uniform_targets_give_zero_lambda():
    O, _ = _indicators(seed=1)
    ref = maxent_reference(O, O.mean(1))
    np.testing.assert_allclose(ref.lam, 0.0, atol=1e-6)
    np.testing.assert_allclose(ref.p0, 1 / O.shape[1], atol=1e-9)


def test_maxent_maximises_entropy_among_feasible():
    O, rng = _indicators(seed=2, k=2)
    t = np.array([0.1, 0.4])
    ref = maxent_reference(O, t)
    H = -np.sum(ref.p0 * ref.log_p0)
    # perturb within the constraint null space: entropy can only drop
    A = np.vstack([O, np.ones(O.shape[1])])
    _, _, vt = np.linalg.svd(A)
    for _ in range(5):
        d = vt[A.shape[0]:].T @ rng.normal(size=O.shape[1] - A.shape[0])
        w = ref.p0 + 1e-4 * d / np.abs(d).max() * ref.p0.min() / 1e-4 * 0.5
        assert np.all(w > 0)
        np.testing.assert_allclose(O @ w, t, atol=1e-9)
        assert -np.sum(w * np.log(w)) <= H + 1e-12


def test_joint_feasibility_detects_nested_contradiction():
    n = 100
    inner = np.zeros(n); inner[:10] = 1          # inner open => outer open
    outer = np.zeros(n); outer[:20] = 1
    O = np.vstack([inner, outer])
    # each constraint alone is strictly feasible, jointly impossible (inner target above outer)
    assert joint_feasibility_margin(O[:1], [0.05]) > 0 and joint_feasibility_margin(O[1:], [0.03]) > 0
    assert joint_feasibility_margin(O, [0.05, 0.03]) == -np.inf
    assert joint_feasibility_margin(O, [0.03, 0.05]) > 0
    # equal targets are only reachable by zeroing the outer-only frames -> boundary (margin 0)
    assert joint_feasibility_margin(O, [0.04, 0.04]) == pytest.approx(0.0, abs=1e-9)


def test_joint_feasibility_margin_is_one_for_uniform_targets():
    O, _ = _indicators(seed=3)
    assert joint_feasibility_margin(O, O.mean(1)) == pytest.approx(1.0, abs=1e-9)


def test_nested_levels_are_cumulative():
    shallow = np.array([1, 0, 0, 0, 1], bool)
    mid = np.array([0, 1, 0, 0, 0], bool)
    deep = np.array([0, 0, 1, 0, 0], bool)
    L1, L2, L3 = nested_levels([shallow, mid, deep])
    np.testing.assert_array_equal(L3, [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(L2, [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(L1, [1, 1, 1, 0, 1])
    assert np.all(L3 <= L2) and np.all(L2 <= L1)
