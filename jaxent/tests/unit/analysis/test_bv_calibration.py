import jax.numpy as jnp
import numpy as np
import pytest

from jaxent.src.analysis.bv_calibration import calibrate_bv_median, effective_log_pf
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters
from jaxent.src.models.HDX.forward import BV_uptake_ForwardPass

T = np.array([0.08, 0.33, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])


def ensemble(n_res=21, n_frames=40, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.0, 6.0, (n_res, n_frames))
    a = rng.uniform(0.0, 1.5, (n_res, n_frames))
    k = rng.uniform(0.5, 20.0, n_res)
    w = rng.dirichlet(np.ones(n_frames))
    return h, a, k, w


def pipeline_uptake(h, a, k, w, mode, bc=0.35, bh=2.0):
    fwd = BV_uptake_ForwardPass(frame_averaging_mode=mode)
    feat = BV_input_features(heavy_contacts=jnp.asarray(h), acceptor_contacts=jnp.asarray(a), k_ints=jnp.asarray(k))
    params = BV_Model_Parameters(bv_bc=jnp.asarray(bc), bv_bh=jnp.asarray(bh), timepoints=jnp.asarray(T))
    return np.asarray(fwd.average_frames(feat, params, jnp.asarray(w)).uptake, float)   # (T, R)


def test_rate_effective_log_pf_matches_pipeline_rate_average():
    h, a, k, w = ensemble()
    eff, at_bound = effective_log_pf(0.35 * h + 2.0 * a, w, "rate")
    U = pipeline_uptake(h, a, k, w, "rate")
    k_bar = -np.log1p(-U[0]) / T[0]
    np.testing.assert_allclose(eff, np.log(k) - np.log(k_bar), rtol=1e-4, atol=1e-4)
    assert not at_bound.any()


def test_frame_uptake_effective_log_pf_is_exact_for_a_single_state():
    h, a, k, _ = ensemble()
    L = np.repeat((0.1 * h + 0.5 * a)[:, :1], 5, axis=1)        # every frame identical
    eff, at_bound = effective_log_pf(L, None, "frame_uptake", k, T)
    inside = ~at_bound
    assert inside.sum() > 10
    np.testing.assert_allclose(eff[inside], L[inside, 0], atol=2e-3)


def test_frame_uptake_effective_rate_fits_the_pipeline_curve():
    h, a, k, w = ensemble()
    L = 0.2 * h + 1.0 * a
    eff, at_bound = effective_log_pf(L, w, "frame_uptake", k, T)
    U = pipeline_uptake(h, a, k, w, "frame_uptake", 0.2, 1.0)   # (T, R)
    k_eff = k * np.exp(-eff)
    sse = lambda kk: ((U - (1 - np.exp(-np.outer(T, kk))))**2).sum(0)
    base = sse(k_eff)
    for f in (0.97, 1.03):                                       # a local least-squares optimum
        assert np.all(base[~at_bound] <= sse(k_eff * f)[~at_bound] + 1e-12)


@pytest.mark.parametrize("mode", ["rate", "frame_uptake", "log_pf"])
@pytest.mark.parametrize("approach", ["offset", "scale"])
def test_calibration_matches_the_target_median(mode, approach):
    h, a, k, w = ensemble(seed=3)
    rng = np.random.default_rng(1)
    target = rng.normal(2.0, 1.0, h.shape[0])
    mask = rng.random(h.shape[0]) < 0.7
    cal = calibrate_bv_median(h, a, target, mask, w, mode, approach, k_ints=k, timepoints=T, bv_bc=0.2, bv_bh=1.0)
    assert cal.model_median == pytest.approx(np.median(target[mask]), abs=1e-6)
    assert cal.n_residues == mask.sum()
    if approach == "scale":
        assert cal.delta == 0.0 and cal.k_int_factor == 1.0
        assert (cal.bv_bc, cal.bv_bh) == pytest.approx((0.2 * cal.s, 1.0 * cal.s))
    else:
        assert cal.s == 1.0 and cal.k_int_factor == pytest.approx(np.exp(-cal.delta))
        # applying the offset as k_int * exp(-delta) gives the same effective ln PF up to the k_int bookkeeping
        if mode == "frame_uptake":
            e_k, _ = effective_log_pf(0.2 * h + 1.0 * a, w, mode, k * cal.k_int_factor, T)
            np.testing.assert_allclose(e_k + cal.delta, cal.effective_log_pf, atol=2e-3)


def test_rate_offset_is_closed_form_and_log_pf_matches_arithmetic_mean():
    h, a, k, w = ensemble(seed=5)
    target = np.full(h.shape[0], 1.5)
    L0 = 0.35 * h + 2.0 * a
    rate = calibrate_bv_median(h, a, target, weights=w, mode="rate")
    eff0, _ = effective_log_pf(L0, w, "rate")
    assert rate.delta == pytest.approx(1.5 - np.median(eff0))
    lp = calibrate_bv_median(h, a, target, weights=None, mode="log_pf", approach="scale")
    assert lp.s == pytest.approx(1.5 / np.median(L0.mean(1)), rel=1e-9)
