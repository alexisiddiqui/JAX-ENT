"""MaxEnt reference distributions over ensemble frames from expectation constraints.

A reference p0 is the maximum-entropy tilt of a base distribution (uniform by default) that matches
constraint expectations:  p0_i ∝ base_i * exp(sum_s lambda_s O_si),  sum_i p0_i O_si = t_s.
lambda is found by minimising the convex dual  log Z(lambda) - lambda.t  (+ a small ridge).

A finite solution exists only if the targets lie in the RELATIVE INTERIOR of the set of achievable
expectations; checking each constraint on its own (min_i O_si < t_s < max_i O_si) is not enough, e.g. two
nested indicators (O_a <= O_b frame-wise) with t_a > t_b are each feasible but jointly impossible, and the
dual then drives lambda to +-infinity and zeroes frames.  :func:`joint_feasibility_margin` checks the
constraints jointly by linear programming.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp


@dataclass(frozen=True)
class MaxEntReference:
    log_p0: np.ndarray        # (n_frames,) normalised log weights
    lam: np.ndarray           # (n_constraints,) multipliers
    achieved: np.ndarray      # (n_constraints,) <O_s>_{p0}
    targets: np.ndarray       # (n_constraints,)
    success: bool             # optimiser converged
    max_abs_err: float        # max |achieved - targets|

    @property
    def p0(self) -> np.ndarray:
        return np.exp(self.log_p0)


def maxent_reference(indicators, targets, log_base=None, ridge: float = 0.0, tol: float = 1e-12,
                     max_iter: int = 200) -> MaxEntReference:
    """MaxEnt tilt of ``log_base`` (default uniform) matching ``indicators @ p0 == targets``.

    indicators: (n_constraints, n_frames) per-frame observables (e.g. 0/1 'open' indicators).
    targets:    (n_constraints,) target expectations.
    ridge:      optional L2 on lambda (biases <O>_p0 - t by -ridge*lambda); check feasibility instead.
    Solved on the convex dual (the objective of the MoPrP recovery-gulf study's ``maxent_exact``) by damped
    Newton to max |<O>_p0 - t| < tol; ``success`` is False if that is not reached (e.g. targets on the boundary,
    see :func:`joint_feasibility_margin`).
    """
    O = np.atleast_2d(np.asarray(indicators, float))
    t = np.asarray(targets, float).reshape(-1)
    if O.shape[0] != t.size:
        raise ValueError(f"{O.shape[0]} indicator rows but {t.size} targets")
    n = O.shape[1]
    lb = np.full(n, -np.log(n)) if log_base is None else np.asarray(log_base, float)
    if lb.shape != (n,):
        raise ValueError(f"log_base has shape {lb.shape}; expected {(n,)}")

    def dual(lam):
        z = lb + lam @ O
        lz = logsumexp(z)
        w = np.exp(z - lz)
        return lz - lam @ t + 0.5 * ridge * lam @ lam, O @ w - t + ridge * lam, w

    # damped Newton on the convex dual: gradient <O>_w - t, Hessian Cov_w(O) (+ ridge); few constraints, so
    # this reaches machine precision where BFGS stalls around 1e-8
    lam = np.zeros(t.size)
    f, g, w = dual(lam)
    success = False
    for _ in range(max_iter):
        if np.max(np.abs(g)) < tol:
            success = True
            break
        m = O @ w
        H = (O * w) @ O.T - np.outer(m, m) + ridge * np.eye(t.size)
        step = np.linalg.solve(H, -g)
        a = 1.0
        while a > 1e-12:
            f_new, g_new, w_new = dual(lam + a * step)
            if f_new <= f + 1e-4 * a * (g @ step) + 1e-14 * max(1.0, abs(f)):   # round-off slack
                break
            a *= 0.5
        if a <= 1e-12:
            break
        lam, f, g, w = lam + a * step, f_new, g_new, w_new
    z = lb + lam @ O
    log_p0 = z - logsumexp(z)
    achieved = O @ np.exp(log_p0)
    return MaxEntReference(log_p0=log_p0, lam=lam, achieved=achieved, targets=t, success=success,
                           max_abs_err=float(np.max(np.abs(achieved - t))))


def joint_feasibility_margin(indicators, targets) -> float:
    """Largest s such that some w with w_i >= s/n, sum w = 1 and indicators @ w = targets exists (LP).

    > 0: targets are in the relative interior of the achievable set -> a finite MaxEnt solution exists.
    = 0 (to tolerance): only boundary solutions (some frames must get zero weight; lambda diverges).
    -inf: no distribution meets the targets at all.
    The margin is scaled by n, so s = 1 means the uniform distribution itself meets the targets.
    """
    O = np.atleast_2d(np.asarray(indicators, float))
    t = np.asarray(targets, float).reshape(-1)
    k, n = O.shape
    # variables x = (w_1..w_n, s); maximise s  <=>  minimise -s
    c = np.zeros(n + 1); c[-1] = -1.0
    A_ub = np.hstack([-np.eye(n), np.full((n, 1), 1.0 / n)])          # s/n - w_i <= 0
    b_ub = np.zeros(n)
    A_eq = np.vstack([np.hstack([O, np.zeros((k, 1))]), np.hstack([np.ones((1, n)), np.zeros((1, 1))])])
    b_eq = np.concatenate([t, [1.0]])
    bounds = [(0, None)] * n + [(None, 1.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status == 2:
        return -np.inf
    if not res.success:
        raise RuntimeError(f"feasibility LP failed: {res.message}")
    return float(res.x[-1])


def nested_levels(open_by_level) -> list[np.ndarray]:
    """Cumulative 'open' indicators for an ordered hierarchy of opening levels (shallow -> deep).

    A frame open at a deeper level counts as open at every shallower level (cumulative EX2 opening):
    level_k = open_k OR open_{k+1} OR ... OR open_deepest.  Returns float arrays, same order as the input.
    """
    levels = [np.asarray(o, bool) for o in open_by_level]
    out, acc = [], np.zeros_like(levels[-1])
    for o in reversed(levels):
        acc = acc | o
        out.append(acc.astype(float))
    return out[::-1]
