"""Effective sample size of the Tris-MD ensemble (self-tuning kNN lazy walk, the MoPrP gci2/stk construction) and the
per-residue variance profiles that would enter a two-sided GCI Sigma = D_exp + lambda * C_ens.

Metric space: per-frame BV ln PF of the fitted residues (targets minus the masked N-tip 2-9), (bc, bh) = (0.35, 2.0).
The self-tuning kernel exp(-d^2/(sigma_i sigma_j)) is invariant to a global scale of ln PF, so one walk serves every
condition; covariances are multiplied by s_cond^2 (the 20-80 BV scale of fitting/calibrate_bv_scale_aSyn.py).

Walk (docs/recovery_gulf_20261103/stk/s0_common.py: build_kernel / walk_G / walk_cov, loaded verbatim from source):
  sigma_i = mean distance to k NN; K_ij = exp(-d^2/(sigma_i sigma_j)) on the symmetric-union kNN support (+ diag);
  alpha = 1/2 density normalisation; S = D^-1/2 Kt D^-1/2; lazy walk mu' = (1 + mu)/2; per-mode inflation
  g = (1 + mu')/(1 - mu') (stationary mode g = 1, cap 2N - 1); C_walk = (1/N^2) F~^T G F~; N_eff = tr C_ens / tr C_walk.

Estimates:
  dense  : evenly spaced (strided) frame subsets of size n, full eigendecomposition (the stk code itself);
  full   : all frames, sparse kNN graph;
           exact   : G F~ = phi1 phi1^T F~ + 4 (I - S)^-1 F~_perp - F~_perp (lazy-walk identity), block CG;
           lanczos : top-m modes of S (eigsh), G = I + sum_{k=2..m} (g_k - 1) phi_k phi_k^T (gci2 truncation convention:
                     un-resolved modes get g = 1, i.e. the lazy-walk x3 floor on fast modes is dropped);
  replicate bracket: the 9 trajectories as independent units, var(replicate means)/9 (gci2 "structural bracket").

  python jaxent/examples/4_aSyn/analysis/ensemble_neff_walk.py [--sizes 100,250,500,1000,2500,5000,10000] [--ks 10,20]
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

import jaxent.src.interfaces.topology as pt
from jaxent.src.models.HDX.BV.features import BV_input_features

HERE = Path(__file__).resolve().parent
EX = HERE.parent
REPO = EX.parents[2]
DATA = EX / "data" / "_aSyn"
STK = REPO / "docs" / "recovery_gulf_20261103" / "stk" / "s0_common.py"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
NTIP = set(range(2, 10))
N_REPLICATES = 9


def load_stk_functions():
    """build_kernel / walk_G / walk_cov from the stk source, without importing the module (its import loads MoPrP)."""
    tree = ast.parse(STK.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("build_kernel", "walk_G", "walk_cov")]
    ns = {"np": np, "cdist": cdist}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(STK), "exec"), ns)
    return ns["build_kernel"], ns["walk_cov"]


def frame_lnpf():
    feat = BV_input_features.load(str(DATA / "tris_MD" / "features" / "features.npz"))
    fres = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(DATA / "tris_MD" / "features" / "topology.json")])
    tres = {int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(DATA / "aSyn_PF_Tris_only.json")}
    keep = np.array([r in tres and r not in NTIP for r in fres])
    X = (0.35 * np.asarray(feat.heavy_contacts, np.float64)[keep] + 2.0 * np.asarray(feat.acceptor_contacts, np.float64)[keep]).T
    return X, fres[keep]  # (N frames, R residues)


# ------------------------------------------------------------------ full ensemble (sparse) ----
def sparse_kernel(X, k):
    from sklearn.neighbors import NearestNeighbors
    N = len(X)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(X)
    dist, idx = nn.kneighbors(X)
    # drop self (exact duplicates may tie with self at distance 0: drop the self index explicitly)
    rows_nn, rows_d = np.empty((N, k), int), np.empty((N, k))
    for i in range(N):
        m = idx[i] != i
        rows_nn[i], rows_d[i] = idx[i][m][:k], dist[i][m][:k]
    sig = rows_d.mean(1)
    r = np.repeat(np.arange(N), k); c = rows_nn.ravel()
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(float).tocoo()                               # symmetric union support
    d2 = np.einsum("ij,ij->i", X[A.row] - X[A.col], X[A.row] - X[A.col])
    K = sp.coo_matrix((np.exp(-d2 / (sig[A.row] * sig[A.col])), (A.row, A.col)), shape=(N, N)).tocsr() + sp.identity(N, format="csr")
    q = np.asarray(K.sum(1)).ravel()
    Kt = sp.diags(1 / np.sqrt(q)) @ K @ sp.diags(1 / np.sqrt(q))
    d = np.asarray(Kt.sum(1)).ravel()
    S = sp.diags(1 / np.sqrt(d)) @ Kt @ sp.diags(1 / np.sqrt(d))
    S = ((S + S.T) * 0.5).tocsr()
    ncomp, labels = connected_components(K, directed=False)
    return S, d, ncomp, labels, dict(n_edges=int((A.nnz) // 2))


def block_cg(Aop, B, tol=1e-8, maxiter=20000):
    """column-wise CG for symmetric PSD Aop on the complement of its null space (B orthogonal to it)."""
    X = np.zeros_like(B); R = B.copy(); P = R.copy(); rs = (R * R).sum(0); b = np.sqrt((B * B).sum(0))
    live = b > 0                                   # zero right-hand sides (constant residues) are solved by x = 0
    b = np.where(live, b, 1.0)
    for it in range(maxiter):
        if not np.any(live):
            return X, it
        AP = Aop(P); den = (P * AP).sum(0)
        a = np.where(live & (den > 0), rs / np.where(den > 0, den, 1.0), 0.0)
        X += P * a; R -= AP * a; rs_new = (R * R).sum(0)
        live = live & (np.sqrt(rs_new) / b >= tol)
        P = R + P * np.where(rs > 0, rs_new / np.where(rs > 0, rs, 1.0), 0.0); rs = rs_new
    return X, maxiter


def walk_full(X, k, ms, exact=True):
    t0 = time.time()
    S, d, ncomp, labels, info = sparse_kernel(X, k)
    N = len(X); Ft = X - X.mean(0); cap = 2 * N - 1
    u = np.sqrt(d) / np.linalg.norm(np.sqrt(d))                               # global stationary vector (g = 1)
    # null space of (I - S): one stationary vector per connected component (sqrt(d) restricted to it); these modes have
    # mu = 1 and get the finite-chain cap g = 2N - 1 (as walk_G), except the global stationary direction u (g = 1).
    V = np.zeros((N, ncomp))
    V[np.arange(N), labels] = np.sqrt(d)
    V /= np.linalg.norm(V, axis=0)
    Ce = np.cov(X, rowvar=False)
    out = dict(k=k, N=N, ncomp=int(ncomp), comp_sizes=np.bincount(labels).tolist(), labels=labels, **info,
               t_kernel=time.time() - t0)
    # exact: G F~ = u u^T F~ + cap (V V^T - u u^T) F~ + 4 (I - S)^+ F_perp - F_perp,  F_perp = F~ - V V^T F~
    PV = V @ (V.T @ Ft); Pu = np.outer(u, u @ Ft)
    Fperp = Ft - PV
    proj = lambda Z: Z - V @ (V.T @ Z)
    if exact:
        Y, iters = block_cg(lambda Z: proj(Z - S @ Z), Fperp)
        GF = Pu + cap * (PV - Pu) + 4 * Y - Fperp
        Cw = Ft.T @ GF / N ** 2
        out.update(exact_N_eff=float(np.trace(Ce) / np.trace(Cw)), exact_cg_iters=int(iters), exact_diag=np.diag(Cw).copy(),
                   t_exact=time.time() - t0)
    else:
        out.update(exact_N_eff=np.nan, exact_cg_iters=0)
    # truncated Lanczos (top-m modes, rest g = 1)
    mu, phi = eigsh(S, k=max(ms) + ncomp, which="LA", tol=1e-10)
    o = np.argsort(-mu); mu, phi = mu[o], phi[:, o]
    if ncomp > 1:   # pin mode 1 to the global stationary vector inside the degenerate mu = 1 space (as build_kernel)
        Qm, _ = np.linalg.qr(np.column_stack([u, phi[:, :ncomp]]))
        phi[:, :ncomp] = Qm[:, :ncomp] * np.sign(Qm[:, :1].sum()); mu[:ncomp] = 1.0
    out["mu2"] = float(mu[1]); out["spectral_gap"] = float(1 - mu[1])
    mul = (1 + mu) / 2; g = np.minimum((1 + mul) / np.clip(1 - mul, 1e-12, None), cap); g[0] = 1.0
    out["mu_first"] = mu[:ncomp + 5].tolist()
    Y = phi.T @ Ft
    for m in ms:
        m = m + ncomp - 1   # resolve the m slowest NON-null modes as well as the null modes
        Cw_m = (Ft.T @ Ft + ((g[1:m] - 1)[:, None] * Y[1:m]).T @ Y[1:m]) / N ** 2
        m = m - ncomp + 1
        out[f"lanczos{m}_N_eff"] = float(np.trace(Ce) / np.trace(Cw_m))
        out[f"lanczos{m}_diag"] = np.diag(Cw_m).copy()
    out["t_total"] = time.time() - t0
    return out, Ce


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="100,250,500,1000,2500,5000,10000")
    ap.add_argument("--ks", default="10,20")
    ap.add_argument("--lanczos", default="10,50,100,300")
    ap.add_argument("--out", type=Path, default=HERE / "_ensemble_neff_20261113")
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--full-exact", action="store_true", help="also the uncapped CG solve on all frames (slow)")
    ap.add_argument("--dense-kernel", action="store_true",
                    help="also the dense (all-pairs) self-tuning kernel on the strided subsets (stk's recommended form)")
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/neff_table.csv + npz")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        return replot(args.out)
    build_kernel, walk_cov = load_stk_functions()
    X, res = frame_lnpf()
    N, R = X.shape
    ks = [int(v) for v in args.ks.split(",")]; sizes = [int(v) for v in args.sizes.split(",")]
    ms = [int(v) for v in args.lanczos.split(",")]
    print(f"frames {N}, residues {R} ({res.min()}-{res.max()})", flush=True)

    # replicate bracket
    rep = np.arange(N) // (N // N_REPLICATES)
    Ce_full = np.cov(X, rowvar=False)
    rm = np.stack([X[rep == j].mean(0) for j in range(N_REPLICATES)])
    rep_var = rm.var(0, ddof=1) / N_REPLICATES
    rows = [dict(method="replicate bracket (9 trajectories)", k=np.nan, n=N, N_eff=float(np.trace(Ce_full) / rep_var.sum()))]
    diag = {"per-frame variance C_ens": np.diag(Ce_full), "independent frames C_ens/N": np.diag(Ce_full) / N,
            "replicate bracket": rep_var}

    # dense strided subsets (the stk code)
    for n in sizes:
        idx = np.linspace(0, N - 1, n).round().astype(int)
        for k in ks:
            if k >= n:
                continue
            t0 = time.time()
            kern = build_kernel(X[idx], k=k)
            Cw, Ce, inf = walk_cov(kern, X[idx])
            rows.append(dict(method="dense strided subset", k=k, n=n, N_eff=inf["N_eff"], lam_geo=inf["lam_geo"],
                             mu2=float(kern["mu"][1]), ncomp=kern["ncomp"], seconds=time.time() - t0))
            if n == max(sizes):
                diag[f"walk dense n={n} k={k}"] = np.diag(Cw)
            print(f"dense n={n:6d} k={k}: N_eff {inf['N_eff']:8.2f}  mu2 {kern['mu'][1]:.5f}  comps {kern['ncomp']}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            del kern

    if args.dense_kernel:
        for n in sizes:
            idx = np.linspace(0, N - 1, n).round().astype(int)
            for k in ks:
                kern = build_kernel(X[idx], k=k, support="dense")
                Cw, Ce, inf = walk_cov(kern, X[idx])
                rows.append(dict(method="dense kernel (all pairs) strided subset", k=k, n=n, N_eff=inf["N_eff"],
                                 lam_geo=inf["lam_geo"], mu2=float(kern["mu"][1]), ncomp=kern["ncomp"]))
                if n == max(sizes):
                    diag[f"walk dense-kernel n={n} k={k}"] = np.diag(Cw)
                del kern

    # truncated vs exact on the largest subset with the sparse code (validates the sparse path against the dense one)
    nmax = max(sizes); idx = np.linspace(0, N - 1, nmax).round().astype(int)
    for k in ks:
        o, _ = walk_full(X[idx], k, ms)
        comp_table(o["labels"], rep[idx], f"subset n={nmax} k={k}", args.out)
        rows.append(dict(method="sparse exact (CG, uncapped) on subset", k=k, n=nmax, N_eff=o["exact_N_eff"], mu2=o["mu2"], ncomp=o["ncomp"]))
        for m in ms:
            rows.append(dict(method=f"sparse Lanczos m={m} on subset", k=k, n=nmax, N_eff=o[f"lanczos{m}_N_eff"]))
        print(f"sparse subset n={nmax} k={k}: exact {o['exact_N_eff']:.2f} | "
              + " ".join(f"m{m} {o[f'lanczos{m}_N_eff']:.2f}" for m in ms), flush=True)

    if not args.skip_full:
        for k in ks:
            o, _ = walk_full(X, k, ms, exact=args.full_exact)
            comp_table(o["labels"], rep, f"all frames k={k}", args.out)
            rows.append(dict(method="sparse exact (CG, uncapped) all frames", k=k, n=N, N_eff=o["exact_N_eff"], mu2=o["mu2"],
                             ncomp=o["ncomp"], seconds=o["t_total"], cg_iters=o["exact_cg_iters"]))
            for m in ms:
                rows.append(dict(method=f"sparse Lanczos m={m} all frames", k=k, n=N, N_eff=o[f"lanczos{m}_N_eff"]))
            diag[f"walk Lanczos m={max(ms)} all frames k={k}"] = o[f"lanczos{max(ms)}_diag"]
            print(f"ALL N={N} k={k}: exact {o['exact_N_eff']:.2f} (CG {o['exact_cg_iters']} it, comps {o['ncomp']}, "
                  f"mu2 {o['mu2']:.6f}) | " + " ".join(f"m{m} {o[f'lanczos{m}_N_eff']:.2f}" for m in ms)
                  + f"  ({o['t_total']:.0f}s)", flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(args.out / "neff_table.csv", index=False)
    np.savez(args.out / "variance_diagonals.npz", residues=res, **{k.replace(" ", "_"): v for k, v in diag.items()})
    print(tab.round(4).to_string(index=False))
    replot(args.out)


# tris_all_combined.xtc order (data/CONTROL_MD_PROVENANCE.md): rod1-3, coil1-3, hairpin1-3, 12,005 frames each
REPLICATE_NAMES = ["rod1", "rod2", "rod3", "coil1", "coil2", "coil3", "hairpin1", "hairpin2", "hairpin3"]


def comp_table(labels, rep, tag, out):
    """cross-tab of connected components against the 9 trajectories (frame // 12005)."""
    ct = pd.crosstab(pd.Series(labels, name="component"), pd.Series(np.asarray(REPLICATE_NAMES)[rep], name="trajectory"))
    ct = ct[[c for c in REPLICATE_NAMES if c in ct.columns]]
    ct.to_csv(out / f"components_{tag.replace(' ', '_').replace('=', '')}.csv")
    print(f"components vs trajectories ({tag}):\n{ct.to_string()}", flush=True)


def replot(out):
    tab = pd.read_csv(out / "neff_table.csv")
    z = np.load(out / "variance_diagonals.npz")
    plot_neff(tab, out)
    plot_profiles(z, out)
    plot_variance_components(z, tab, out)


def plot_neff(tab, out):
    fig, ax = plt.subplots(figsize=(8, 5))
    style = {("dense strided subset", 10): ("o-", "#1f77b4"), ("dense strided subset", 20): ("o-", "#d62728"),
             ("dense kernel (all pairs) strided subset", 10): ("s--", "#1f77b4"),
             ("dense kernel (all pairs) strided subset", 20): ("s--", "#d62728")}
    names = {"dense strided subset": "kNN-union kernel (gci2/stk primary)", "dense kernel (all pairs) strided subset":
             "dense kernel (stk recommended for selection)"}
    for (meth, k), (mk, col) in style.items():
        g = tab[(tab.method == meth) & (tab.k == k)].sort_values("n")
        if len(g):
            ax.plot(g.n, g.N_eff, mk, color=col, label=f"{names[meth]}, k={k} (exact, all modes)")
    for k, col in ((10, "#1f77b4"), (20, "#d62728")):
        g = tab[(tab.method.str.startswith("sparse Lanczos")) & (tab.method.str.endswith("all frames")) & (tab.k == k)]
        if len(g):
            r = g[g.method == g.method.iloc[-1]]
            ax.plot([r.n.iloc[0]], [r.N_eff.iloc[0]], "*", ms=15, color=col,
                    label=f"kNN-union, all 108k frames, Lanczos {r.method.iloc[0].split()[2]} k={k}")
        g = tab[(tab.method.str.startswith("sparse Lanczos m=300 on subset")) & (tab.k == k)]
        if len(g):
            ax.plot([g.n.iloc[0]], [g.N_eff.iloc[0]], "x", ms=10, mew=2, color=col, label=f"Lanczos m=300 on the 10K subset, k={k}")
    r = tab[tab.method.str.startswith("replicate")]
    ax.axhline(r.N_eff.iloc[0], color="0.3", lw=1.5, label=f"replicate bracket (9 trajectories) = {r.N_eff.iloc[0]:.1f}")
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("frames in the evenly spaced subset (n); stars = all 108,045")
    ax.set_ylabel("N_eff = tr C_ens / tr C_walk"); ax.legend(fontsize=7)
    ax.set_title("Tris-MD effective sample size: self-tuning lazy walk vs subset size", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "neff_vs_subset.png", dpi=160); plt.close(fig)


def plot_profiles(z, out):
    """per-residue SD of ln PF: measured (SD/k_obs) vs the ensemble terms, scaled by each condition's BV scale s."""
    res = z["residues"]
    calib = pd.read_csv(sorted(EX.glob("fitting/_resPF_noNtip_MSE_2000_*_stage1/calibration.csv"))[-1]).set_index("condition")
    sig = pd.read_csv(DATA / "aSyn_PF_sigma.csv", index_col=0)
    ens = [("independent frames C_ens/N", "independent_frames_C_ens/N", "0.75", ":"),
           ("replicate bracket (N_eff 15)", "replicate_bracket", "#2ca02c", "-"),
           ("dense-kernel walk n=10K k=20", "walk_dense-kernel_n=10000_k=20", "#ff7f0e", "-"),
           ("dense-kernel walk n=10K k=10", "walk_dense-kernel_n=10000_k=10", "#ff7f0e", "--"),
           ("kNN-union walk, all frames k=20", "walk_Lanczos_m=300_all_frames_k=20", "#9467bd", "-")]
    ens = [e for e in ens if e[1] in z.files]
    fig, axes = plt.subplots(len(CONDITIONS), 2, figsize=(15, 3.0 * len(CONDITIONS)), sharex=True,
                             gridspec_kw=dict(width_ratios=[3, 2]))
    for (ax, axr), cond in zip(axes, CONDITIONS):
        s = float(calib.loc[cond, "s"])
        meas = sig[cond].reindex(res).to_numpy(float)
        floor = np.nanmedian(meas[meas > 0]); mf = np.maximum(np.nan_to_num(meas), floor)   # as used (max(SD/k, median))
        ax.plot(res, np.where(meas > 0, meas, np.nan), ".", color="0.35", ms=3, label="measured SD/k_obs (raw)")
        ax.plot(res, mf, "k-", lw=1.6, label=f"measured, floored at median {floor:.3f} (used in loss B / GCI)")
        ax.plot(res, s * np.sqrt(z["per-frame_variance_C_ens"]), color="0.55", lw=0.9, label="per-frame SD (C_ens diag)")
        for lab, key, col, ls in ens:
            ax.plot(res, s * np.sqrt(z[key]), color=col, ls=ls, lw=1.2, label=f"{lab}: SE of mean")
            if not lab.startswith("independent"):
                axr.plot(res, s ** 2 * z[key] / mf ** 2, color=col, ls=ls, lw=1.2, label=lab)
        axr.axhline(1, color="k", lw=0.7); axr.set_yscale("log"); axr.set_ylim(1e-3, 1e3)
        axr.set_title(f"{cond}: ensemble variance / floored measured variance", fontsize=8.5)
        for a in (ax, axr):
            a.axvspan(114, 140, color="0.94", zorder=0)
        ax.set_yscale("log"); ax.set_ylabel("SD of ln PF"); ax.set_ylim(1e-3, 2)
        ax.set_title(f"{cond}  (BV scale s = {s:.3f}; ensemble terms x s)", fontsize=9)
    axes[0, 0].legend(fontsize=6.5, ncol=2, loc="lower left"); axes[0, 1].legend(fontsize=6.5, loc="lower left")
    axes[-1, 0].set_xlabel("residue (grey = tail)"); axes[-1, 1].set_xlabel("residue")
    fig.tight_layout(); fig.savefig(out / "variance_profiles.png", dpi=150); plt.close(fig)


def plot_variance_components(z, tab, out):
    """Per-residue (diagonal) VARIANCES of ln PF: the components and the two proposed GCI combinations, per condition.

    Components (ensemble terms in X = 0.35 Nc + 2 Nh units, multiplied by the condition's BV scale s^2):
      measured        sigma^2, sigma = SD/k_obs (raw) and max(sigma, condition median) (floored, as used now)
      C_ens           per-frame variance (ensemble spread, not an uncertainty of the mean)
      lambda C_ens    MoPrP form, lambda = 1/N_eff (global scalar): replicate bracket and dense-kernel walk (n=10K, k=10/20)
      per-residue SE  replicate bracket Var(9 trajectory means)/9 and dense-kernel walk diag(C_walk) (shape not forced
                      to follow C_ens)
    Combinations (MoPrP GCI form Sigma = D_exp + lambda C_ens, D_exp = floored measured):
      A  D_exp + C_ens / N_eff(replicate)      B  D_exp + C_ens / N_eff(dense walk), k=10..20 band
    Log y axis, variance on the left and SD on the right (same curve: log var = 2 log SD).  Right-most panel = marginal
    distribution of each curve across residues (box: quartiles, whiskers 5-95 %)."""
    res = z["residues"]
    calib = pd.read_csv(sorted(EX.glob("fitting/_resPF_noNtip_MSE_2000_*_stage1/calibration.csv"))[-1]).set_index("condition")
    sig = pd.read_csv(DATA / "aSyn_PF_sigma.csv", index_col=0)
    n_rep = float(tab.loc[tab.method.str.startswith("replicate"), "N_eff"].iloc[0])
    dk = tab[tab.method.str.startswith("dense kernel")]
    n_d = {k: float(dk[(dk.k == k) & (dk.n == dk.n.max())].N_eff.iloc[0]) for k in (10, 20)}
    nmax = int(dk.n.max())
    Ce = z["per-frame_variance_C_ens"]
    C = dict(meas="#000000", rep="#2ca02c", dense="#ff7f0e", A="#1f77b4", B="#d62728", ens="0.6")
    rows = []
    fig, axes = plt.subplots(len(CONDITIONS), 4, figsize=(20, 3.3 * len(CONDITIONS)), sharex="col",
                             gridspec_kw=dict(width_ratios=[3, 3, 1.6, 1.4]))
    for ax_c, ax_m, ax_f, ax_b in axes:
        ax_m.sharey(ax_c); ax_b.sharey(ax_c)
    for (ax_c, ax_m, ax_f, ax_b), cond in zip(axes, CONDITIONS):
        s2 = float(calib.loc[cond, "s"]) ** 2
        raw = sig[cond].reindex(res).to_numpy(float) ** 2
        floor = np.nanmedian(raw[raw > 0]); D = np.maximum(np.nan_to_num(raw), floor)
        comp = {"measured raw": raw, "measured floored (D_exp)": D, "C_ens per-frame": s2 * Ce,
                f"C_ens/N_eff replicate ({n_rep:.1f})": s2 * Ce / n_rep,
                f"C_ens/N_eff dense k=10 ({n_d[10]:.1f})": s2 * Ce / n_d[10],
                f"C_ens/N_eff dense k=20 ({n_d[20]:.1f})": s2 * Ce / n_d[20],
                "replicate SE^2 per residue": s2 * z["replicate_bracket"],
                "dense walk diag k=10": s2 * z[f"walk_dense-kernel_n={nmax}_k=10"],
                "dense walk diag k=20": s2 * z[f"walk_dense-kernel_n={nmax}_k=20"]}
        A = D + comp[f"C_ens/N_eff replicate ({n_rep:.1f})"]
        B10, B20 = D + comp[f"C_ens/N_eff dense k=10 ({n_d[10]:.1f})"], D + comp[f"C_ens/N_eff dense k=20 ({n_d[20]:.1f})"]
        comb = {"A: D_exp + C_ens/N_eff(replicate)": A, "B: D_exp + C_ens/N_eff(dense k=10)": B10,
                "B: D_exp + C_ens/N_eff(dense k=20)": B20,
                "A': D_exp + replicate SE^2 per residue": D + comp["replicate SE^2 per residue"],
                "B': D_exp + dense walk diag k=10": D + comp["dense walk diag k=10"]}
        for name, v in {**comp, **comb}.items():
            rows.append(pd.DataFrame(dict(condition=cond, residue=res, quantity=name, variance=v)))
        # components
        ax_c.plot(res, np.where(raw > 0, raw, np.nan), ".", color="0.4", ms=3, label="measured (SD/k_obs)^2, raw")
        ax_c.plot(res, D, "-", color=C["meas"], lw=1.6, label=f"measured, floored at median (D_exp)")
        ax_c.plot(res, s2 * Ce, "-", color=C["ens"], lw=1.0, label="C_ens: per-frame ensemble variance")
        ax_c.plot(res, comp[f"C_ens/N_eff replicate ({n_rep:.1f})"], "-", color=C["rep"], lw=1.4,
                  label=f"C_ens / {n_rep:.1f} (replicate N_eff)")
        ax_c.fill_between(res, comp[f"C_ens/N_eff dense k=20 ({n_d[20]:.1f})"], comp[f"C_ens/N_eff dense k=10 ({n_d[10]:.1f})"],
                          color=C["dense"], alpha=0.35, lw=0, label=f"C_ens / {n_d[10]:.0f}..{n_d[20]:.0f} (dense walk N_eff, k=10..20)")
        ax_c.plot(res, comp["replicate SE^2 per residue"], ":", color=C["rep"], lw=1.2, label="replicate SE^2, per residue")
        ax_c.plot(res, comp["dense walk diag k=10"], ":", color=C["dense"], lw=1.2, label="dense walk diag(C_walk), k=10")
        # combinations
        ax_m.plot(res, D, "-", color=C["meas"], lw=1.0, alpha=0.6, label="D_exp alone (current)")
        ax_m.plot(res, A, "-", color=C["A"], lw=1.8, label="A = D_exp + C_ens/N_eff(replicate)")
        ax_m.fill_between(res, B20, B10, color=C["B"], alpha=0.35, lw=0, label="B = D_exp + C_ens/N_eff(dense), k=10..20")
        ax_m.plot(res, B10, "-", color=C["B"], lw=1.0)
        ax_m.plot(res, comb["A': D_exp + replicate SE^2 per residue"], ":", color=C["A"], lw=1.2,
                  label="A' (per-residue replicate SE^2)")
        ax_m.plot(res, comb["B': D_exp + dense walk diag k=10"], ":", color=C["B"], lw=1.2, label="B' (per-residue walk diag, k=10)")
        # ensemble share of the combined variance
        ax_f.plot(res, (A - D) / A, "-", color=C["A"], lw=1.6, label="A")
        ax_f.fill_between(res, (B20 - D) / B20, (B10 - D) / B10, color=C["B"], alpha=0.35, lw=0, label="B (k=10..20)")
        ax_f.axhline(0.5, color="k", lw=0.6, ls="--"); ax_f.set_ylim(0, 1)
        ax_f.set_ylabel("ensemble share of variance"); ax_f.set_title(f"{cond}: ensemble / (measured + ensemble)", fontsize=8.5)
        # marginals across residues
        box = [(raw[raw > 0], "meas raw", "0.4"), (D, "D_exp", C["meas"]), (s2 * Ce, "C_ens", C["ens"]),
               (comp[f"C_ens/N_eff replicate ({n_rep:.1f})"], "C/N rep", C["rep"]),
               (comp[f"C_ens/N_eff dense k=10 ({n_d[10]:.1f})"], "C/N d10", C["dense"]),
               (comp[f"C_ens/N_eff dense k=20 ({n_d[20]:.1f})"], "C/N d20", C["dense"]),
               (A, "A", C["A"]), (B10, "B k10", C["B"]), (B20, "B k20", C["B"])]
        bp = ax_b.boxplot([b[0] for b in box], whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
        for patch, b in zip(bp["boxes"], box):
            patch.set_facecolor(b[2]); patch.set_alpha(0.55)
        ax_b.set_xticks(range(1, len(box) + 1), [b[1] for b in box], rotation=70, fontsize=7)
        ax_b.set_title("across residues", fontsize=8.5)
        for a in (ax_c, ax_m, ax_f):
            a.axvspan(114, 140, color="0.94", zorder=0)
        ax_c.set_yscale("log"); ax_c.set_ylim(1e-5, 3e1); ax_c.set_ylabel("variance of ln PF")
        ax_c.set_title(f"{cond}: components  (BV scale s = {s2 ** 0.5:.3f}; ensemble terms x s^2)", fontsize=8.5)
        ax_m.set_title(f"{cond}: proposed GCI variances  Sigma = D_exp + lambda C_ens", fontsize=8.5)
        sec = ax_m.secondary_yaxis("right", functions=(np.sqrt, np.square)); sec.set_ylabel("SD of ln PF", fontsize=8)
        sec = ax_b.secondary_yaxis("right", functions=(np.sqrt, np.square)); sec.set_ylabel("SD of ln PF", fontsize=8)
    axes[0, 0].legend(fontsize=6.3, ncol=2, loc="upper left"); axes[0, 1].legend(fontsize=6.3, ncol=2, loc="upper left")
    axes[0, 2].legend(fontsize=6.5, loc="upper left")
    for j in range(3):
        axes[-1, j].set_xlabel("residue (grey = tail 114-140)")
    fig.suptitle("aSyn Tris-MD: per-residue variance components (diagonals) and the two proposed combinations", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "variance_components.png", dpi=150); plt.close(fig)
    long = pd.concat(rows, ignore_index=True)
    long.to_csv(out / "variance_components_per_residue.csv", index=False)
    med = long.assign(region=np.where(long.residue >= 114, "tail 114-140", "10-113")).groupby(
        ["condition", "quantity", "region"]).variance.median().unstack(["region"])
    med["all"] = long.groupby(["condition", "quantity"]).variance.median()
    med.to_csv(out / "variance_components_medians.csv")
    pd.set_option("display.width", 200)
    print(med.round(5).to_string())


if __name__ == "__main__":
    main()
