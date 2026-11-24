"""analysis.bv_calibration.pool_frames: pooled weighted ensemble for the median BV calibration."""
import numpy as np
import pytest

from jaxent.src.analysis.bv_calibration import calibrate_bv_median, pool_frames


def _ens(rng, n_res, n_fr):
    return rng.uniform(0, 10, (n_res, n_fr)), rng.uniform(0, 3, (n_res, n_fr)), rng.dirichlet(np.ones(n_fr))


def test_pooled_weights_give_each_ensemble_its_mass():
    rng = np.random.default_rng(0)
    (h1, a1, w1), (h2, a2, w2) = _ens(rng, 7, 5), _ens(rng, 7, 9)
    h, a, w = pool_frames([h1, h2], [a1, a2], [w1, 3 * w2], mix=[1, 3])
    assert h.shape == a.shape == (7, 14) and w.shape == (14,)
    np.testing.assert_allclose([w[:5].sum(), w[5:].sum()], [0.25, 0.75])
    np.testing.assert_allclose(w[5:] / 0.75, w2)
    np.testing.assert_array_equal(h[:, 5:], h2)


def test_single_ensemble_pool_reproduces_its_calibration():
    rng = np.random.default_rng(1)
    h1, a1, w1 = _ens(rng, 30, 6)
    y = rng.uniform(1, 8, 30)
    ref = calibrate_bv_median(h1, a1, y, None, w1, "rate", "offset")
    h, a, w = pool_frames([h1], [a1], [w1])
    assert calibrate_bv_median(h, a, y, None, w, "rate", "offset").delta == pytest.approx(ref.delta)
    # duplicating an ensemble with equal mass changes nothing
    h, a, w = pool_frames([h1, h1], [a1, a1], [w1, w1])
    assert calibrate_bv_median(h, a, y, None, w, "rate", "offset").delta == pytest.approx(ref.delta)


def test_validation():
    rng = np.random.default_rng(2)
    h1, a1, w1 = _ens(rng, 4, 3)
    h2, a2, w2 = _ens(rng, 5, 3)
    with pytest.raises(ValueError):
        pool_frames([h1, h2], [a1, a2], [w1, w2])
    with pytest.raises(ValueError):
        pool_frames([h1], [a1], [w1, w1])
    with pytest.raises(ValueError):
        pool_frames([h1, h1], [a1, a1], [w1, w1], mix=[1, -1])
