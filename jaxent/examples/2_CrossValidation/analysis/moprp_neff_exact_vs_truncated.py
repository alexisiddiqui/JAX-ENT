"""MoPrP check of the self-tuning kNN lazy-walk N_eff: exact (dense, all modes; the stk code) vs truncated Lanczos.

Per ensemble (AF2_MSAss, AF2_filtered; 500 frames), metric space = stk's per-frame scaled-BV ln PF
max(0.35 Nc + 2.0 Nh + delta, 0) (stk/s0_common.moprp_lnpf), F = the same ln PF (so N_eff = tr C_ens / tr C_walk in
ln PF space, the quantity used for aSyn).  Compared:
  dense exact    : stk build_kernel + walk_cov (full eigendecomposition, cap 2N-1)
  Lanczos m      : sparse kNN graph, top-m modes, G = I + sum_{k=2..m} (g_k - 1) phi phi^T (gci2 truncation convention)
  CG (uncapped)  : sparse exact solve of the lazy-walk identity without the 2N-1 cap on near-null modes
(sparse path = jaxent/examples/4_aSyn/analysis/ensemble_neff_walk.walk_full).

Run from the MAIN checkout root (the stk loader reads MoPrP data via repo-relative paths), with PYTHONPATH pointing at
the tree that holds this file:
  PYTHONPATH=<tree> .venv/bin/python <tree>/jaxent/examples/2_CrossValidation/analysis/moprp_neff_exact_vs_truncated.py
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[3]
STK_DIR = Path(os.getcwd()) / "artifacts" / "recovery_gulf_20261103" / "stk"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="10,20")
    ap.add_argument("--lanczos", default="10,50,100,300")
    ap.add_argument("--full-dir", type=Path, default=None,
                    help="also compare the 500 cluster representatives with the FULL ensembles featurised here "
                         "(features_<ens>.npz / topology_<ens>.json, e.g. fitting/jaxENT/_featurise_a101_k109_full)")
    ap.add_argument("--sizes", default="100,250,500,1000,2500,5000,10000,0", help="strided subset sizes; 0 = all frames")
    ap.add_argument("--out", type=Path, default=TREE / "jaxent/examples/2_CrossValidation/analysis/_moprp_neff_check_20261113")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(STK_DIR))
    import s0_common as K  # stk shared code (loads MoPrP inputs)
    spec = importlib.util.spec_from_file_location("ewalk", TREE / "jaxent/examples/4_aSyn/analysis/ensemble_neff_walk.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    ks = [int(v) for v in args.ks.split(",")]; ms = [int(v) for v in args.lanczos.split(",")]
    rows = []
    for ens in ("AF2_MSAss", "AF2_filtered"):
        X = K.moprp_lnpf(ens)
        for k in ks:
            kern = K.build_kernel(X, k=k)
            Cw, Ce, inf = K.walk_cov(kern, X)
            ms_ok = [m for m in ms if m + kern["ncomp"] < len(X) - 1]
            o, _ = W.walk_full(X, k, ms_ok)
            row = dict(ensemble=ens, k=k, N=len(X), ncomp=kern["ncomp"], mu2=float(kern["mu"][1]),
                       dense_exact_N_eff=inf["N_eff"], dense_exact_lam_geo=inf["lam_geo"],
                       sparse_ncomp=o["ncomp"], CG_uncapped_N_eff=o["exact_N_eff"])
            for m in ms_ok:
                row[f"lanczos_m{m}_N_eff"] = o[f"lanczos{m}_N_eff"]
                row[f"lanczos_m{m}_rel_err_%"] = 100 * (o[f"lanczos{m}_N_eff"] / inf["N_eff"] - 1)
            rows.append(row)
            print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(args.out / "moprp_neff_exact_vs_truncated.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(4).T.to_string())
    if args.full_dir is not None:
        full_vs_clustered(K, ks, [int(v) for v in args.sizes.split(",")], args.full_dir.resolve(), args.out)


def full_vs_clustered(K, ks, sizes, full_dir, out):
    """N_eff of the 500 cluster representatives vs evenly spaced subsets of the full AF2 ensembles (same ln PF metric:
    max(0.35 Nc + 2.0 Nh + delta, 0), delta of the stk/pop matched model), kNN-union and dense kernels, all modes."""
    import json
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for ens in ("AF2_MSAss", "AF2_filtered"):
        Xc = K.moprp_lnpf(ens)
        delta = K.Q.POP_MODELS[f"{ens}|shift_clamp0|matched"]["delta"]
        z = np.load(full_dir / f"features_{ens}.npz")
        top_full = json.loads((full_dir / f"topology_{ens}.json").read_text())
        top_clu = json.loads((Path(os.getcwd()) / "jaxent/examples/2_CrossValidation/fitting/jaxENT/_featurise_a101_k109"
                              / f"topology_{ens}.json").read_text())
        if top_full != top_clu:
            raise ValueError(f"{ens}: full and clustered topologies differ")
        Xf = np.maximum(0.35 * np.asarray(z["heavy_contacts"], float) + 2.0 * np.asarray(z["acceptor_contacts"], float)
                        + delta, 0.0).T
        print(f"{ens}: clustered {Xc.shape}, full {Xf.shape}, delta {delta}", flush=True)
        sets = [("500 cluster representatives", Xc, len(Xc))]
        for n in sizes:
            n = len(Xf) if n == 0 else n
            if n <= len(Xf):
                idx = np.linspace(0, len(Xf) - 1, n).round().astype(int)
                sets.append(("full ensemble, evenly spaced subset" if n < len(Xf) else "full ensemble, all frames", Xf[idx], n))
        for label, X, n in sets:
            for k in ks:
                for support in ("union", "dense"):
                    t0 = time.time()
                    kern = K.build_kernel(X, k=k, support=support)
                    Cw, Ce, inf = K.walk_cov(kern, X)
                    rows.append(dict(ensemble=ens, set=label, n=n, k=k, kernel="kNN-union" if support == "union" else "dense",
                                     N_eff=inf["N_eff"], lam_geo=inf["lam_geo"], mu2=float(kern["mu"][1]),
                                     ncomp=kern["ncomp"], seconds=time.time() - t0))
                    print(f"  {label:38s} n={n:6d} k={k} {support:5s}: N_eff {inf['N_eff']:8.2f} comps {kern['ncomp']} "
                          f"({time.time()-t0:.0f}s)", flush=True)
                    del kern
    t = pd.DataFrame(rows)
    t.to_csv(out / "moprp_neff_full_vs_clustered.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, ens in zip(axes, ("AF2_MSAss", "AF2_filtered")):
        for (kern, k), (mk, col) in {("kNN-union", 10): ("o-", "#1f77b4"), ("kNN-union", 20): ("o-", "#d62728"),
                                     ("dense", 10): ("s--", "#1f77b4"), ("dense", 20): ("s--", "#d62728")}.items():
            g = t[(t.ensemble == ens) & (t.kernel == kern) & (t.k == k) & t.set.str.startswith("full")].sort_values("n")
            ax.plot(g.n, g.N_eff, mk, color=col, label=f"full ensemble subsets, {kern}, k={k}")
            c = t[(t.ensemble == ens) & (t.kernel == kern) & (t.k == k) & t.set.str.startswith("500")]
            ax.plot(c.n, c.N_eff, "*", ms=15, color=col, mec="k", label=f"500 cluster reps, {kern}, k={k}")
        ax.axhline(1, color="k", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ens, fontsize=10)
        ax.set_xlabel("frames (evenly spaced subset of the full AF2 ensemble)")
    axes[0].set_ylabel("N_eff = tr C_ens / tr C_walk (ln PF space)"); axes[0].legend(fontsize=6.5)
    fig.suptitle("MoPrP: self-tuning lazy-walk N_eff, full ensemble vs the 500 cluster representatives", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "moprp_neff_full_vs_clustered.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
