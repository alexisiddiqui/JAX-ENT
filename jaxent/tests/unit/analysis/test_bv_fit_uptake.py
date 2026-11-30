"""analysis.bv_calibration.fit_bv_uptake / bv_uptake: fixed-weight least-squares BV fit on peptide uptake."""
import numpy as np
import pytest

from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_uptake


def _system(seed=0, n_res=12, n_fr=20, n_pep=6):
    rng = np.random.default_rng(seed)
    H = rng.uniform(0, 8, (n_res, n_fr))
    A = rng.uniform(0, 2, (n_res, n_fr))
    k = rng.uniform(0.5, 50, n_res)
    w = rng.dirichlet(np.ones(n_fr))
    M = np.zeros((n_pep, n_res))
    for p in range(n_pep):
        r = rng.choice(n_res, 4, replace=False)
        M[p, r] = 0.25
    t = np.geomspace(0.05, 500, 7)
    return H, A, k, w, M, t


@pytest.mark.parametrize("mode", ["frame_uptake", "rate"])
def test_gradient_matches_finite_difference(mode):
    H, A, k, w, M, t = _system()
    x, eps = np.array([0.4, 1.7]), 1e-6
    _, dP = bv_uptake(*x, H, A, k, w, M, t, mode, grad=True)
    for i in range(2):
        e = np.eye(2)[i]*eps
        fd = (bv_uptake(*(x+e), H, A, k, w, M, t, mode)-bv_uptake(*(x-e), H, A, k, w, M, t, mode))/(2*eps)
        np.testing.assert_allclose(dP[i], fd, rtol=1e-5, atol=1e-9)


def test_frame_uptake_is_weighted_mean_of_single_frame_uptakes():
    H, A, k, w, M, t = _system(1)
    P = bv_uptake(0.35, 2.0, H, A, k, w, M, t)
    per = [bv_uptake(0.35, 2.0, H[:, [i]], A[:, [i]], k, None, M, t) for i in range(H.shape[1])]
    np.testing.assert_allclose(P, np.tensordot(w, np.array(per), 1), atol=1e-12)


@pytest.mark.parametrize("mode", ["frame_uptake", "rate"])
def test_recovers_known_parameters_and_rows(mode):
    H, A, k, w, M, t = _system(2)
    y = bv_uptake(0.5, 1.2, H, A, k, w, M, t, mode)
    fit = fit_bv_uptake(H, A, k, w, M, t, y, 0.05, mode=mode)
    assert fit.success and fit.bc == pytest.approx(0.5, abs=1e-4) and fit.bh == pytest.approx(1.2, abs=1e-3)
    assert fit.chi2_cell < 1e-8 < fit.chi2_cell_start and fit.n_cells == y.size
    # rows: a peptide with a corrupted target is ignored when left out
    y_bad = y.copy()
    y_bad[0] = 1.0
    fit_rows = fit_bv_uptake(H, A, k, w, M, t, y_bad, 0.05, rows=range(1, M.shape[0]), mode=mode)
    assert fit_rows.bc == pytest.approx(0.5, abs=1e-4) and fit_rows.n_cells == y[1:].size


def test_standard_errors_match_noise_scatter():
    H, A, k, w, M, t = _system(3, n_res=30, n_fr=15, n_pep=15)
    y0 = bv_uptake(0.4, 1.5, H, A, k, w, M, t)
    rng = np.random.default_rng(4)
    fits = [fit_bv_uptake(H, A, k, w, M, t, y0+rng.normal(0, 0.01, y0.shape), 0.01) for _ in range(40)]
    sd = np.std([[f.bc, f.bh] for f in fits], axis=0)
    np.testing.assert_allclose(sd, fits[0].se, rtol=0.35)


def test_l2_penalty_path_moves_from_free_fit_to_center():
    H, A, k, w, M, t = _system(5)
    y = bv_uptake(0.6, 1.0, H, A, k, w, M, t)
    free = fit_bv_uptake(H, A, k, w, M, t, y, 0.05, x0=(0.35, 2.0))
    assert free.bc == pytest.approx(0.6, abs=1e-3)
    path = [fit_bv_uptake(H, A, k, w, M, t, y, 0.05, x0=(0.35, 2.0), l2=lam) for lam in (1e-2, 1, 1e2, 1e6)]
    d = [np.hypot((f.bc-0.35)/0.35, (f.bh-2.0)/2.0) for f in path]
    assert all(a >= b for a, b in zip(d, d[1:])) and d[-1] < 1e-3
    assert all(f.chi2_cell >= free.chi2_cell-1e-12 for f in path)
    assert path[-1].chi2_cell_start == pytest.approx(free.chi2_cell_start)   # data term at x0, penalty excluded
    # penalised objective gradient: the stationary point satisfies d(chi2)/dx = -2 l2 (x-c)/c^2
    f, lam, x = path[1], 1.0, np.array([path[1].bc, path[1].bh])
    eps = 1e-6
    g = []
    for i in range(2):
        e = np.eye(2)[i]*eps
        chi = lambda xx: np.mean(((y-bv_uptake(*xx, H, A, k, w, M, t))/0.05)**2)
        g.append((chi(x+e)-chi(x-e))/(2*eps))
    c = np.array([0.35, 2.0])
    np.testing.assert_allclose(g, -2*lam*(x-c)/c**2, rtol=1e-2, atol=1e-4)


def _groups(n_res, seed=6):
    rng = np.random.default_rng(seed)
    return np.stack([np.ones(n_res), (rng.uniform(size=n_res) < 0.3).astype(float)], axis=1)


@pytest.mark.parametrize("mode", ["frame_uptake", "rate"])
def test_offset_forward_and_gradient(mode):
    from jaxent.src.analysis.bv_calibration import bv_uptake
    H, A, k, w, M, t = _system(7)
    G = _groups(len(k))
    o = np.array([0.3, -0.8])
    P = bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o)
    np.testing.assert_allclose(P, bv_uptake(0.4, 1.7, H, A, k*np.exp(G@o), w, M, t, mode), atol=1e-14)
    _, dP = bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, grad=True, rate_offset_groups=G, log_k_offsets=o)
    assert dP.shape[0] == 4
    eps = 1e-6
    for g in range(2):
        e = np.eye(2)[g]*eps
        fd = (bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o+e)
              - bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o-e))/(2*eps)
        np.testing.assert_allclose(dP[2+g], fd, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("free", [(False, False, True, True), (True, True, True, True), (True, True, False, False)])
def test_fit_bv_offset_recovers_free_entries(free):
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_offset_uptake
    H, A, k, w, M, t = _system(8, n_res=30, n_fr=15, n_pep=15)
    G = _groups(len(k))
    truth = np.array([0.35, 2.0, 0.0, 0.0])
    truth[np.array(free)] = np.array([0.45, 1.5, 0.4, -0.6])[np.array(free)]
    y = bv_uptake(*truth[:2], H, A, k, w, M, t, rate_offset_groups=G, log_k_offsets=truth[2:])
    fit = fit_bv_offset_uptake(H, A, k, w, M, t, y, 0.02, G, x0=(0.35, 2.0, 0.0, 0.0), free=free)
    assert fit.success
    np.testing.assert_allclose(fit.x, truth, atol=2e-3)
    assert fit.chi2_cell < 1e-6
    # bc/bh-only matches fit_bv_uptake
    if free == (True, True, False, False):
        ref = fit_bv_uptake(H, A, k, w, M, t, y, 0.02)
        np.testing.assert_allclose([fit.bc, fit.bh], [ref.bc, ref.bh], atol=1e-4)
    # huge ridge -> start
    stiff = fit_bv_offset_uptake(H, A, k, w, M, t, y, 0.02, G, x0=(0.35, 2.0, 0.0, 0.0), free=free, l2=1e8)
    np.testing.assert_allclose(stiff.x, [0.35, 2.0, 0.0, 0.0], atol=1e-3)


@pytest.mark.parametrize("mode", ["frame_uptake", "rate"])
def test_frame_offset_maps_forward_and_gradient(mode):
    from jaxent.src.analysis.bv_calibration import bv_uptake
    H, A, k, w, M, t = _system(9)
    w = w.copy()
    w[3] = 0.0                                              # a dropped frame must drop its map column too
    w /= w.sum()
    rng = np.random.default_rng(10)
    F = rng.uniform(0, 1, (2,)+H.shape)
    c = np.array([0.7, -0.4])
    G = _groups(len(k))
    o = np.array([0.2, 0.3])
    P = bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o,
                  frame_offset_maps=F, frame_offset_coefs=c)
    # a per-frame offset that is constant over frames equals a residue group offset
    Fc = np.broadcast_to(G[:, 1][:, None], H.shape)[None]
    np.testing.assert_allclose(
        bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, frame_offset_maps=Fc, frame_offset_coefs=[0.3]),
        bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=[0.0, 0.3]), atol=1e-13)
    _, dP = bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, grad=True, rate_offset_groups=G, log_k_offsets=o,
                      frame_offset_maps=F, frame_offset_coefs=c)
    assert dP.shape[0] == 2+2+2
    eps = 1e-6
    for m in range(2):
        e = np.eye(2)[m]*eps
        fd = (bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o,
                        frame_offset_maps=F, frame_offset_coefs=c+e)
              - bv_uptake(0.4, 1.7, H, A, k, w, M, t, mode, rate_offset_groups=G, log_k_offsets=o,
                          frame_offset_maps=F, frame_offset_coefs=c-e))/(2*eps)
        np.testing.assert_allclose(dP[4+m], fd, rtol=1e-5, atol=1e-9)
    assert np.isfinite(P).all()


def test_fit_recovers_frame_offset_coefficient():
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_offset_uptake
    H, A, k, w, M, t = _system(11, n_res=30, n_fr=15, n_pep=15)
    G = _groups(len(k))
    F = np.random.default_rng(12).uniform(0, 2, (1,)+H.shape)
    y = bv_uptake(0.35, 2.0, H, A, k, w, M, t, rate_offset_groups=G, log_k_offsets=[0.1, 0.0],
                  frame_offset_maps=F, frame_offset_coefs=[1.3])
    fit = fit_bv_offset_uptake(H, A, k, w, M, t, y, 0.02, G, x0=(0.35, 2.0, 0.0, 0.0, 1.0),
                               free=(False, False, True, False, True), frame_offset_maps=F)
    assert fit.success
    np.testing.assert_allclose(fit.x, [0.35, 2.0, 0.1, 0.0, 1.3], atol=2e-3)
