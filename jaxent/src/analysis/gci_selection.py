"""Held-out GCI scoring and candidate selection (rule D) for reweighting sweeps.

Shared by the example selectors (TeaA ISO, MoPrP, aSyn).  A sweep produces candidate frame weights w (the prior
and the final state of every regularisation strength S); each candidate is scored on the held-out cells with

    z_i = (y_i - yhat_i(w)) / sigma_i

and the selectors are

  rule D            ESS >= ess_min, then the fewest Sidak-flagged cells (|z| > t_n), then the minimum
                    F = 1/2 sum z^2 + KL(w || p0)
  min held-out chi2 argmin mean z^2   (the sigma-weighted validation MSE)
  min held-out MSE  argmin mean r^2   (sigma-free)

``sigma`` is whatever the caller treats as the per-cell noise SD: the measured sigma ("GCI_measured") or the
measured sigma combined with an ensemble term, sigma^2 + Var_frames / N_eff ("GCI_ens").  The GCI triple
T_n / S_n / Q_n (max |z|, standardised sum, standardised sum of squares) uses a diagonal Sigma with the family-wise
alpha split three ways.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

ALPHA = 0.05


def sidak_threshold(n: int, alpha: float = ALPHA) -> float:
    """Per-cell |z| threshold for n independent N(0, 1) cells at family-wise level alpha (Sidak)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return float(norm.ppf(0.5 + 0.5 * (1.0 - alpha) ** (1.0 / n)))


def gci_triple(z, alpha: float = ALPHA) -> dict:
    """GCI T_n (max |z|), S_n (sum z / sqrt n), Q_n ((sum z^2 - n) / sqrt(2n)) with diagonal Sigma.

    The family-wise alpha is split three ways (1 - (1 - alpha)^(1/3) each).  ``gci_code`` is "P" when all three
    pass, otherwise the failing letters (t, s, q); a trailing "o" marks Q_n below its lower threshold
    (residuals smaller than sigma implies, i.e. over-dispersed sigma).
    """
    z = np.ravel(np.asarray(z, dtype=float))
    n = len(z)
    each = 1.0 - (1.0 - alpha) ** (1.0 / 3.0)
    t_thr = sidak_threshold(n, each)
    s_thr, q_thr = float(norm.ppf(1.0 - each / 2.0)), float(norm.ppf(1.0 - each))
    T = float(np.abs(z).max())
    S = float(z.sum() / np.sqrt(n))
    Q = float((np.sum(z**2) - n) / np.sqrt(2.0 * n))
    code = ("" if T <= t_thr else "t") + ("" if abs(S) <= s_thr else "s") + ("" if Q <= q_thr else "q")
    return dict(T_n=T, S_n=S, Q_n=Q, gci_code=(code or "P") + ("o" if Q < -q_thr else ""),
                gci_tT=t_thr, gci_thrS=s_thr, gci_thrQ=q_thr)


def ess_fraction(w) -> float:
    """Kish effective sample size as a fraction of the number of frames, for normalised weights."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    return float(1.0 / np.sum(w**2) / len(w))


def kl_divergence(w, log_p0=None) -> float:
    """KL(w || p0) for normalised weights; p0 uniform when ``log_p0`` is None (log p0 need not be normalised)."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    if log_p0 is None:
        log_p0 = np.full(len(w), -np.log(len(w)))
    else:
        log_p0 = np.asarray(log_p0, dtype=float)
        log_p0 = log_p0 - np.logaddexp.reduce(log_p0)
    pos = w > 0
    return float(np.sum(w[pos] * (np.log(w[pos]) - log_p0[pos])))


def heldout_scores(y, pred, sigma, w, log_p0=None, groups: Sequence | np.ndarray | None = None,
                   alpha: float = ALPHA) -> dict:
    """Score one candidate on the held-out cells.

    y, pred, sigma: held-out targets, predictions and per-cell noise SD (any shape; flattened together).
    w: the candidate's frame weights; log_p0: the KL reference (uniform when None).
    groups: optional label per cell; ``group_flags`` counts the distinct groups with a flagged cell (cells that
    share one measurement, e.g. residues of one peptide, are not independent).
    """
    y, pred, sigma = (np.ravel(np.asarray(a, dtype=float)) for a in (y, pred, sigma))
    if not (len(y) == len(pred) == len(sigma)):
        raise ValueError("y, pred and sigma must have the same number of cells")
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    r = y - pred
    z = r / sigma
    n = len(z)
    t_n = sidak_threshold(n, alpha)
    flags = np.abs(z) > t_n
    kl = kl_divergence(w, log_p0)
    out = dict(n_cells=n, ESS=ess_fraction(w), KL=kl, ho_mse=float(np.mean(r**2)), ho_chi2=float(np.mean(z**2)),
               t_n=t_n, n_flags=int(flags.sum()), F=float(0.5 * np.sum(z**2) + kl), max_abs_z=float(np.abs(z).max()))
    if groups is not None:
        groups = np.ravel(np.asarray(groups))
        if len(groups) != n:
            raise ValueError("groups must have one label per cell")
        out["group_flags"] = int(len(set(groups[flags].tolist())))
    out.update(gci_triple(z, alpha))
    return out


def select_rule_d(candidates: pd.DataFrame, ess_min: float = 0.10, flags: str = "n_flags", F: str = "F",
                  ess: str = "ESS"):
    """Index of the rule D pick: among candidates with ESS >= ess_min, the fewest flags, then the minimum F.

    Raises ValueError when no candidate reaches ess_min (the prior always does, so a sweep that includes the
    prior always has a pick).
    """
    eligible = candidates[candidates[ess] >= ess_min]
    if eligible.empty:
        raise ValueError(f"no candidate with {ess} >= {ess_min}")
    fewest = eligible[eligible[flags] == eligible[flags].min()]
    return fewest[F].idxmin()


def select_min(candidates: pd.DataFrame, column: str):
    """Index of the candidate minimising ``column`` (e.g. ho_chi2 for min validation sigma-MSE, ho_mse for
    min validation MSE)."""
    return candidates[column].idxmin()
