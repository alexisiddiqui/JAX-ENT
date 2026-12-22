"""Median calibration of the BV protection-factor prior against residue protection factors.

A BV forward model (ln PF_{r,i} = bc N^c_{r,i} + bh N^h_{r,i} per residue r and frame i) can be systematically
over- or under-protected relative to measured residue protection factors.  This module sets ONE scalar so that
the median over a residue set of the ensemble's *effective* ln PF matches the median of the target ln PF.  Two
forms of the scalar are supported:

  offset   ln PF -> ln PF + delta        (in the uptake forward this is k_int -> k_int * exp(-delta))
  scale    ln PF -> s * ln PF            (equivalently bc, bh -> s * bc, s * bh; there is no intercept)

The effective ln PF of a residue depends on how the forward model averages frames, so the calibration does too:

  rate          the frame-averaged rate k_bar = sum_i w_i k_int exp(-ln PF_i) gives
                ln PF_eff = -ln sum_i w_i exp(-ln PF_i)              (k_int cancels; exact)
  frame_uptake  the frame-averaged uptake D(t) = sum_i w_i (1 - exp(-k_int exp(-ln PF_i) t)) is not a single
                exponential; ln PF_eff = ln k_int - ln k_eff with k_eff the least-squares single-exponential rate
                for D(t) at the experimental timepoints.  k_eff is searched in the window the timepoints can resolve
                ([0.1 / t_max, 10 / t_min], as hdx_rate_mixture.rate_bounds); residues whose best k_eff sits on a
                window edge are reported (their ln PF_eff is a bound, not an estimate).
  log_pf        the arithmetic frame mean sum_i w_i ln PF_i (geometric-mean PF), matching neither uptake mode;
                provided for comparison with earlier calibrations.

The calibrated scalar is a prior setting for the forward model, not a fitted parameter: it is chosen once from the
protection factors (no uptake data enter) and held fixed, or used as the centre of a BV-parameter penalty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from jaxent.src.analysis.hdx_rate_mixture import rate_bounds

MODES = ("rate", "frame_uptake", "log_pf")
APPROACHES = ("offset", "scale")


def _weights(weights, n_frames):
    if weights is None:
        return np.full(n_frames, 1.0 / n_frames)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.shape[0] != n_frames or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, one per frame")
    return w / w.sum()


def effective_log_pf(log_pf, weights=None, mode: str = "rate", k_ints=None, timepoints=None,
                     n_grid: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    """Per-residue effective ln PF of a weighted ensemble under one averaging mode.

    log_pf: (n_residues, n_frames); weights: (n_frames,) or None (uniform).
    k_ints, timepoints: required for frame_uptake (same reciprocal time unit).
    Returns (ln PF_eff (n_residues,), at_bound (n_residues,) bool; always False except for frame_uptake).
    """
    L = np.asarray(log_pf, dtype=float)
    if L.ndim != 2:
        raise ValueError("log_pf must be (n_residues, n_frames)")
    w = _weights(weights, L.shape[1])
    at_bound = np.zeros(L.shape[0], dtype=bool)
    if mode == "log_pf":
        return L @ w, at_bound
    pos = w > 0
    if mode == "rate":
        return -logsumexp(-L[:, pos], b=w[pos][None, :], axis=1), at_bound
    if mode != "frame_uptake":
        raise ValueError(f"mode must be one of {MODES}")
    if k_ints is None or timepoints is None:
        raise ValueError("frame_uptake needs k_ints and timepoints")
    k = np.asarray(k_ints, dtype=float).reshape(-1)
    t = np.asarray(timepoints, dtype=float).reshape(-1)
    if k.shape[0] != L.shape[0] or np.any(k <= 0):
        raise ValueError("k_ints must be positive, one per residue")
    rates = k[:, None] * np.exp(-L[:, pos])                                     # (R, F+)
    D = -np.einsum("rft,f->rt", np.expm1(-rates[:, :, None] * t[None, None, :]), w[pos])   # (R, T)
    lo, hi = rate_bounds(t)
    grid = np.linspace(np.log(lo), np.log(hi), n_grid)
    B = -np.expm1(-np.exp(grid)[None, :] * t[:, None])                          # (T, G)
    sse = (D**2).sum(1)[:, None] - 2.0 * D @ B + (B**2).sum(0)[None, :]         # (R, G)
    j = np.argmin(sse, axis=1)
    at_bound = (j == 0) | (j == n_grid - 1)
    jj = np.clip(j, 1, n_grid - 2)
    r = np.arange(L.shape[0])
    y0, y1, y2 = sse[r, jj - 1], sse[r, jj], sse[r, jj + 1]
    den = y0 - 2.0 * y1 + y2
    step = np.where(den > 0, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0)
    log_k = grid[jj] + np.clip(step, -1.0, 1.0) * (grid[1] - grid[0])
    log_k = np.where(at_bound, grid[j], log_k)
    return np.log(k) - log_k, at_bound


@dataclass(frozen=True)
class BVMedianCalibration:
    """Result of calibrate_bv_median.  Apply as: bc, bh = bv_bc, bv_bh and k_int -> k_int * k_int_factor."""

    approach: str
    mode: str
    s: float
    delta: float
    bv_bc: float
    bv_bh: float
    k_int_factor: float
    target_median: float
    model_median: float
    uncalibrated_median: float
    n_residues: int
    n_at_bound: int
    effective_log_pf: np.ndarray = field(repr=False)
    at_bound: np.ndarray = field(repr=False)


def calibrate_bv_median(heavy_contacts, acceptor_contacts, target_log_pf, mask=None, weights=None,
                        mode: str = "rate", approach: str = "offset", k_ints=None, timepoints=None,
                        bv_bc: float = 0.35, bv_bh: float = 2.0) -> BVMedianCalibration:
    """Offset or scale so that median_mask(ln PF_eff) equals median_mask(target ln PF).

    heavy_contacts, acceptor_contacts: (n_residues, n_frames) BV features; target_log_pf: (n_residues,) natural-log
    protection factors aligned to the feature residues; mask: residues used for the medians (default: all finite
    targets).  weights: frame weights (default uniform).  bv_bc, bv_bh: the uncalibrated BV parameters.
    """
    if approach not in APPROACHES:
        raise ValueError(f"approach must be one of {APPROACHES}")
    h = np.asarray(heavy_contacts, dtype=float)
    a = np.asarray(acceptor_contacts, dtype=float)
    y = np.asarray(target_log_pf, dtype=float).reshape(-1)
    if h.shape != a.shape or h.ndim != 2 or y.shape[0] != h.shape[0]:
        raise ValueError("contacts must be (n_residues, n_frames) and target_log_pf (n_residues,)")
    m = np.isfinite(y) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
    if m.shape[0] != h.shape[0] or not m.any() or not np.isfinite(y[m]).all():
        raise ValueError("mask must select residues with finite targets")
    L0 = bv_bc * h + bv_bh * a
    target = float(np.median(y[m]))

    def eff(L):
        return effective_log_pf(L, weights, mode, k_ints, timepoints)

    def gap(x):
        e, _ = eff(L0 + x if approach == "offset" else x * L0)
        return float(np.median(e[m])) - target

    e0, _ = eff(L0)
    uncal = float(np.median(e0[m]))
    if approach == "offset":
        x = target - uncal
        if mode != "rate" and mode != "log_pf":      # the shift factors out of rate / log_pf exactly
            lo, hi = x - 2.0, x + 2.0
            while gap(lo) > 0:
                lo -= 4.0
            while gap(hi) < 0:
                hi += 4.0
            x = brentq(gap, lo, hi, xtol=1e-10)
        s, delta = 1.0, float(x)
    else:
        lo, hi = 1e-3, 1.0
        while gap(hi) < 0:
            hi *= 2.0
            if hi > 1e3:
                raise ValueError("no scale reaches the target median")
        if gap(lo) > 0:
            raise ValueError("target median is below the smallest scale's median")
        s, delta = float(brentq(gap, lo, hi, xtol=1e-12)), 0.0
    e, b = eff(L0 + delta if approach == "offset" else s * L0)
    return BVMedianCalibration(approach=approach, mode=mode, s=s, delta=delta, bv_bc=s * bv_bc, bv_bh=s * bv_bh,
                               k_int_factor=float(np.exp(-delta)), target_median=target,
                               model_median=float(np.median(e[m])), uncalibrated_median=uncal,
                               n_residues=int(m.sum()), n_at_bound=int(b[m].sum()), effective_log_pf=e,
                               at_bound=b)


def pool_frames(heavy_contacts, acceptor_contacts, weights, mix=None):
    """Pool several ensembles' frames into one weighted ensemble for ``calibrate_bv_median``.

    heavy_contacts, acceptor_contacts: sequences of (n_residues, n_frames_e) arrays, one per ensemble, on the same
    residues; weights: one frame-weight vector per ensemble (None = uniform; each is normalised); mix: ensemble
    masses (default equal, normalised).  Returns (heavy, acceptor, weights) with frames concatenated and pooled
    weights mix_e * w_{e,i}, so the pooled ensemble gives each ensemble the mass mix_e regardless of its frame count.
    """
    if not (len(heavy_contacts) == len(acceptor_contacts) == len(weights)) or len(heavy_contacts) == 0:
        raise ValueError("need one heavy, acceptor and weight entry per ensemble")
    hs = [np.asarray(h, dtype=float) for h in heavy_contacts]
    as_ = [np.asarray(a, dtype=float) for a in acceptor_contacts]
    for h, a in zip(hs, as_):
        if h.ndim != 2 or h.shape != a.shape or h.shape[0] != hs[0].shape[0]:
            raise ValueError("contacts must be (n_residues, n_frames) on the same residues for every ensemble")
    m = np.full(len(hs), 1.0 / len(hs)) if mix is None else np.asarray(mix, dtype=float)
    if m.shape != (len(hs),) or (m < 0).any() or m.sum() <= 0:
        raise ValueError("mix must give one non-negative mass per ensemble")
    m = m / m.sum()
    w = np.concatenate([mk * _weights(wk, h.shape[1]) for mk, wk, h in zip(m, weights, hs)])
    return np.concatenate(hs, axis=1), np.concatenate(as_, axis=1), w


@dataclass
class BVUptakeFit:
    """Result of ``fit_bv_uptake``: least-squares bc, bh at fixed frame weights."""

    bc: float
    bh: float
    chi2_cell: float                 # mean z^2 over the fitted cells at (bc, bh)
    chi2_cell_start: float           # the same at x0
    n_cells: int
    se: np.ndarray                   # (2,) Gauss-Newton standard errors of (bc, bh), sigma taken as given
    se_scaled: np.ndarray            # (2,) the same scaled by sqrt(chi2 / dof) (sigma rescaled to the fit)
    corr: float                      # Gauss-Newton correlation of bc and bh
    success: bool
    message: str
    nit: int


def bv_uptake(bc, bh, heavy_contacts, acceptor_contacts, k_ints, weights, peptide_map, timepoints,
              mode: str = "frame_uptake", grad: bool = False, rate_offset_groups=None, log_k_offsets=None,
              frame_offset_maps=None, frame_offset_coefs=None):
    """Peptide uptake of a weighted ensemble under BV, ln PF_{r,i} = bc N^h_{r,i} + bh N^a_{r,i}.

    heavy_contacts, acceptor_contacts: (n_residues, n_frames); k_ints: (n_residues,) (any delta / residue offsets
    already applied); weights: (n_frames,); peptide_map: (n_peptides, n_residues) residue -> peptide averaging
    matrix; timepoints: (n_t,) in the reciprocal unit of k_ints.  mode: "frame_uptake" (frame-averaged uptake,
    the jaxent frame_uptake forward) or "rate" (frame-averaged rate).  Returns P (n_peptides, n_t) and, with
    grad=True, also dP/d(bc, bh) as (2, n_peptides, n_t).
    rate_offset_groups (n_residues, n_groups) with log_k_offsets (n_groups,): k_int[r] -> k_int[r] *
    exp(sum_g groups[r, g] offsets[g]) (as BV_uptake_ForwardPass.set_rate_offset_groups); the gradient then has
    2 + n_groups rows, d/d(bc, bh, offsets...).
    frame_offset_maps (n_maps, n_residues, n_frames) with frame_offset_coefs (n_maps,): per-frame ln k offsets,
    ln k_{r,i} += sum_m coefs[m] maps[m, r, i] (e.g. a per-frame, distance-scaled charge effect); the gradient then
    gains n_maps rows d/d(coefs...) after the group offsets.
    """
    H = np.asarray(heavy_contacts, float)
    A = np.asarray(acceptor_contacts, float)
    w = _weights(weights, H.shape[1])
    keep = w > 0
    H, A, w = H[:, keep], A[:, keep], w[keep]
    if frame_offset_maps is not None:
        F = np.asarray(frame_offset_maps, float)
        c = np.asarray(frame_offset_coefs, float).reshape(-1)
        if F.ndim != 3 or F.shape[0] != c.shape[0] or F.shape[1] != H.shape[0] or F.shape[2] != keep.shape[0]:
            raise ValueError("frame_offset_maps (n_maps, n_residues, n_frames) must match coefs and the contacts")
        F = F[:, :, keep]
        Fsum = np.tensordot(c, F, 1)
    else:
        F = np.zeros((0,)+H.shape)
        Fsum = 0.0
    k = np.asarray(k_ints, float).reshape(-1)
    M = np.asarray(peptide_map, float)
    t = np.asarray(timepoints, float).reshape(-1)
    if H.shape != A.shape or k.shape[0] != H.shape[0] or M.shape[1] != H.shape[0]:
        raise ValueError("contacts (n_residues, n_frames), k_ints (n_residues,), peptide_map (n_peptides, n_residues)")
    if rate_offset_groups is not None:
        Gr = np.asarray(rate_offset_groups, float)
        o = np.asarray(log_k_offsets, float).reshape(-1)
        if Gr.shape != (k.shape[0], o.shape[0]):
            raise ValueError("rate_offset_groups (n_residues, n_groups) must match log_k_offsets (n_groups,)")
        k = k*np.exp(Gr@o)
    else:
        Gr = np.zeros((k.shape[0], 0))
    K = k[:, None]*np.exp(-(bc*H+bh*A)+Fsum)                             # (r, f)
    if mode == "frame_uptake":
        E = np.exp(-K[:, :, None]*t[None, None, :])                      # (r, f, t)
        U = 1-np.einsum("rft,f->rt", E, w)
        if grad:
            G = E*K[:, :, None]*t[None, None, :]                         # d(exp(-K t))/d(ln PF)
            dU = np.stack([-np.einsum("rft,rf,f->rt", G, H, w), -np.einsum("rft,rf,f->rt", G, A, w)])
            dlnk = np.einsum("rft,f->rt", G, w)                          # dU/d ln k_r
            dU = np.concatenate([dU, Gr.T[:, :, None]*dlnk[None], np.einsum("rft,mrf,f->mrt", G, F, w)])
    elif mode == "rate":
        kbar = K@w
        e = np.exp(-kbar[:, None]*t[None])
        U = 1-e
        if grad:
            dU = np.stack([-(e*t[None])*((K*H)@w)[:, None], -(e*t[None])*((K*A)@w)[:, None]])
            dlnk = (e*t[None])*kbar[:, None]
            dU = np.concatenate([dU, Gr.T[:, :, None]*dlnk[None],
                                 (e*t[None])[None]*np.einsum("rf,mrf,f->mr", K, F, w)[:, :, None]])
    else:
        raise ValueError(f"mode must be frame_uptake or rate, got {mode!r}")
    P = M@U
    if not grad:
        return P
    return P, np.einsum("pr,irt->ipt", M, dU)


def fit_bv_uptake(heavy_contacts, acceptor_contacts, k_ints, weights, peptide_map, timepoints, target, sigma,
                  rows=None, mode: str = "frame_uptake", x0=(0.35, 2.0), bounds=((0.0, None), (0.0, None)),
                  l2: float = 0.0, l2_center=None, l2_scale=None) -> BVUptakeFit:
    """Fit bc, bh by sigma-weighted least squares on peptide uptake with the frame weights held fixed.

    target, sigma: (n_peptides, n_t) (sigma broadcastable); rows: peptide indices entering the fit (default all).
    Minimises mean(((target - P) / sigma)^2) over the selected cells with L-BFGS-B (analytic gradient); standard
    errors from the Gauss-Newton approximation cov = (J^T J)^-1, J = dz/d(bc, bh) with z = (target - P)/sigma.
    delta, residue rate offsets and the averaging mode stay as given (put them in k_ints / mode).
    l2 > 0 adds the ridge penalty l2 * sum(((x - l2_center) / l2_scale)^2) to the objective (l2_center defaults to
    x0, l2_scale to l2_center, i.e. a relative pull); chi2_cell / se still describe the data term alone.
    """
    from scipy.optimize import minimize
    y = np.asarray(target, float)
    s = np.broadcast_to(np.asarray(sigma, float), y.shape)
    idx = np.arange(y.shape[0]) if rows is None else np.asarray(rows, int)
    y, s = y[idx], s[idx]
    M = np.asarray(peptide_map, float)[idx]
    n = y.size

    x0 = np.asarray(x0, float)
    c = x0 if l2_center is None else np.asarray(l2_center, float)
    sc = c if l2_scale is None else np.asarray(l2_scale, float)
    if l2 > 0 and np.any(sc <= 0):
        raise ValueError("l2_scale must be positive")

    def f(x):
        P, dP = bv_uptake(x[0], x[1], heavy_contacts, acceptor_contacts, k_ints, weights, M, timepoints, mode,
                          grad=True)
        z = (y-P)/s
        val, g = float(np.mean(z**2)), -2*np.einsum("pt,ipt->i", z/s, dP)/n
        if l2 > 0:
            u = (x-c)/sc
            val, g = val+l2*float(u@u), g+2*l2*u/sc
        return val, g

    chi0 = f(x0)[0]-(l2*float(((x0-c)/sc)@((x0-c)/sc)) if l2 > 0 else 0.0)   # data term at x0
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    P, dP = bv_uptake(res.x[0], res.x[1], heavy_contacts, acceptor_contacts, k_ints, weights, M, timepoints, mode,
                      grad=True)
    z = (y-P)/s
    J = -(dP/s[None]).reshape(2, -1).T
    cov = np.linalg.inv(J.T@J)
    se = np.sqrt(np.diag(cov))
    chi2 = float(np.sum(z**2))
    return BVUptakeFit(bc=float(res.x[0]), bh=float(res.x[1]), chi2_cell=chi2/n, chi2_cell_start=chi0, n_cells=n,
                       se=se, se_scaled=se*np.sqrt(chi2/(n-2)), corr=float(cov[0, 1]/(se[0]*se[1])),
                       success=bool(res.success), message=str(res.message), nit=int(res.nit))


@dataclass
class BVOffsetUptakeFit:
    """Result of ``fit_bv_offset_uptake``: x = (bc, bh, offsets...) with the free entries fitted."""

    x: np.ndarray                    # (2 + n_groups,) bc, bh, log_k_offsets
    free: np.ndarray                 # (2 + n_groups,) bool
    chi2_cell: float                 # mean z^2 over the fitted cells (data term only)
    chi2_cell_start: float
    n_cells: int
    se: np.ndarray                   # Gauss-Newton SE of the free entries (NaN for fixed)
    success: bool
    message: str
    nit: int

    @property
    def bc(self):
        return float(self.x[0])

    @property
    def bh(self):
        return float(self.x[1])

    @property
    def offsets(self):
        return self.x[2:]


def fit_bv_offset_uptake(heavy_contacts, acceptor_contacts, k_ints, weights, peptide_map, timepoints, target, sigma,
                         rate_offset_groups, x0, free, rows=None, mode: str = "frame_uptake", l2: float = 0.0,
                         l2_scale=None, bv_bounds=(0.0, None), frame_offset_maps=None) -> BVOffsetUptakeFit:
    """Fit any subset of (bc, bh, log_k_offsets) on peptide uptake at fixed frame weights.

    x0: (2 + n_groups [+ n_maps],) start AND ridge centre; free: bool mask of the fitted entries; with
    frame_offset_maps (n_maps, n_residues, n_frames) the last n_maps entries are their coefficients (bv_uptake).  Objective
    mean(z^2) + l2 * sum_free(((x - x0) / l2_scale)^2), l2_scale (2 + n_groups,) (default: |x0| for bc, bh and 1
    for the offsets, i.e. a relative pull on bc/bh and a ln-unit pull on the offsets).  L-BFGS-B, analytic gradient.
    """
    from scipy.optimize import minimize
    y = np.asarray(target, float)
    s = np.broadcast_to(np.asarray(sigma, float), y.shape)
    idx = np.arange(y.shape[0]) if rows is None else np.asarray(rows, int)
    y, s = y[idx], s[idx]
    M = np.asarray(peptide_map, float)[idx]
    n = y.size
    Gr = np.asarray(rate_offset_groups, float)
    x0 = np.asarray(x0, float)
    free = np.asarray(free, bool)
    nm = 0 if frame_offset_maps is None else int(np.shape(frame_offset_maps)[0])
    ng = Gr.shape[1]
    if x0.shape != (2+ng+nm,) or free.shape != x0.shape:
        raise ValueError("x0 / free must have 2 + n_groups + n_maps entries")
    sc = (np.concatenate([np.abs(x0[:2]), np.ones(ng), np.where(np.abs(x0[2+ng:]) > 0, np.abs(x0[2+ng:]), 1.0)])
          if l2_scale is None else np.asarray(l2_scale, float))
    if l2 > 0 and np.any(sc[free] <= 0):
        raise ValueError("l2_scale must be positive on the free entries")

    def full(xf):
        x = x0.copy()
        x[free] = xf
        return x

    def data(x):
        P, dP = bv_uptake(x[0], x[1], heavy_contacts, acceptor_contacts, k_ints, weights, M, timepoints, mode,
                          grad=True, rate_offset_groups=Gr, log_k_offsets=x[2:2+ng],
                          frame_offset_maps=frame_offset_maps, frame_offset_coefs=x[2+ng:] if nm else None)
        return (y-P)/s, dP

    def f(xf):
        x = full(xf)
        z, dP = data(x)
        val, g = float(np.mean(z**2)), -2*np.einsum("pt,ipt->i", z/s, dP)/n
        if l2 > 0:
            u = (x-x0)/np.where(sc > 0, sc, 1.0)
            val += l2*float(u[free]@u[free])
            g = g+2*l2*u/np.where(sc > 0, sc, 1.0)
        return val, g[free]

    bounds = [bv_bounds, bv_bounds] + [(None, None)]*(ng+nm)
    chi0 = float(np.mean(data(x0)[0]**2))
    res = minimize(f, x0[free], jac=True, method="L-BFGS-B", bounds=[b for b, m in zip(bounds, free) if m])
    x = full(res.x)
    z, dP = data(x)
    J = -(dP[free]/s[None]).reshape(int(free.sum()), -1).T
    se = np.full(x.shape, np.nan)
    try:
        se[free] = np.sqrt(np.diag(np.linalg.inv(J.T@J)))
    except np.linalg.LinAlgError:
        pass
    return BVOffsetUptakeFit(x=x, free=free, chi2_cell=float(np.mean(z**2)), chi2_cell_start=chi0, n_cells=n, se=se,
                             success=bool(res.success), message=str(res.message), nit=int(res.nit))
