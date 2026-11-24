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
