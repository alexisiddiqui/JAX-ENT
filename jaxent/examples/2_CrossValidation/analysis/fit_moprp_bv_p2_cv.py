"""Cross-validated BV fit (bc, bh) on MoPrP peptide uptake at the pooled p2(p1) weights, rule-D selection per fold.

Weights: p2 (run_moprp_recipe_sidecars.py --phase p2-prior, <campaign>/p0/hierC_p2), both ensembles pooled 50/50
(bv_calibration.pool_frames), held fixed.  delta -3.300 and the PROPKA His64 theta held fixed (the cal-poolhis-offset
k_int), frame_uptake averaging (user, 2026-11-27).

Per (split type, peptide set, fold): candidates = ridge fits on the fold's TRAINING peptides,
    min  mean_train z^2 + lambda * [((bc - 0.35)/0.35)^2 + ((bh - 2.0)/2.0)^2]
over a lambda sweep (0 = free fit ... large = 0.35 / 2.0), plus the default 0.35 / 2.0 itself.  Each candidate is
scored on the fold's HELD-OUT peptides with the pooled prediction: Sidak flags (|z| > t_n, alpha 0.05, n = held-out
cells), F = 1/2 sum z^2, GCI T_n/S_n/Q_n.  Rule D = fewest flags, ties by min F (the weights are fixed, so the
KL term of the reweighting rule D is a constant and drops out; no ESS filter, user 2026-11-27).  Rule C = min held-out
chi2/cell, reported.

Split types: blocks (6 folds), sequence_cluster_stratified (the campaign's 3 folds), and the pair splits
(stratified_pairs, sequence_cluster_pairs; 3 partitions x 2 directions; runner --phase splits).  Peptide sets: all 14, and
without 60-74 / 68-75 (dropped from the training AND held-out sets of the same folds, so folds stay comparable).
NB: p2 inherits p1's leakage (p1 averages fits trained on every blocks fold's held-out peptides).

  python .../fit_moprp_bv_p2_cv.py --campaign <abs campaign dir> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent/"fitting"/"jaxENT"/"run_moprp_recipe_sidecars.py"
ARM = "kl_hierCp1soft_p0_adam0.1_cal-poolhis-offset-frameuptake"     # source of the poolhis features (k_int)
MODE = "frame_uptake"
PEPTIDE_SETS = {"all14": (), "x60-74_68-75": ("60-74", "68-75")}
SPLIT_TYPES = ("blocks", "sequence_cluster_stratified", "stratified_pairs", "sequence_cluster_pairs")
LAMBDAS = (0.0, *np.logspace(-4, 3, 15).tolist())          # + the default itself (lambda = inf)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    R = load_module("R", RUNNER)
    S = load_module("S", HERE/"select_moprp_recipe_sidecars.py")
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_uptake, pool_frames
    from jaxent.src.models.HDX.BV.features import BV_input_features
    import pandas as pd
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    ens_in = {}
    for ens in R.ENSEMBLES:
        sc = S.Scorer(str(args.campaign), ens)
        spec = R.build_specs(args.campaign, ensembles=(ens,), arms=(ARM,), splits=(0,))[0]
        f = BV_input_features.load(str(spec.features_dir/f"features_{ens}.npz"))
        h, a, k = (np.asarray(x, float) for x in (f.heavy_contacts, f.acceptor_contacts, f.k_ints))
        if not (np.array_equal(h, sc.h) and np.array_equal(a, sc.a)):
            raise ValueError(f"{ens}: poolhis contacts differ from the scorer's")
        p2 = np.load(args.campaign/"p0"/R.P2_VARIANT/f"logp0_{ens}.npz")["p0"]
        gap = np.abs(bv_uptake(R.BC, R.BH, h, a, k, p2, sc.M, sc.T, MODE)
                     - sc.pred_general(p2, R.BC, R.BH, MODE, k=k)).max()
        if gap > 1e-10:
            raise ValueError(f"{ens}: library forward differs from the scorer by {gap}")
        ens_in[ens] = dict(sc=sc, h=h, a=a, k=k, p2=p2)
    e0, e1 = (ens_in[e] for e in R.ENSEMBLES)
    if not np.array_equal(e0["k"], e1["k"]):
        raise ValueError("k_int differs between ensembles: one pooled BV fit needs one k_int")
    sc0 = e0["sc"]
    for name in ("M", "y", "sig", "T"):
        if not np.array_equal(getattr(sc0, name), getattr(e1["sc"], name)):
            raise ValueError(f"{name} differs between ensembles")
    H, A, W = pool_frames([e0["h"], e1["h"]], [e0["a"], e1["a"]], [e0["p2"], e1["p2"]], mix=R.POOL_MIX)
    labels = list(sc0.labels)
    x_def = np.array([R.BC, R.BH])

    def pred(bc, bh, h=H, a=A, w=W):
        return bv_uptake(bc, bh, h, a, e0["k"], w, sc0.M, sc0.T, MODE)

    def zrows(P, rows):
        return ((sc0.y[rows]-P[rows])/sc0.sig[rows]).ravel()

    rows_c, folds_rec = [], []
    for split_type in SPLIT_TYPES:
        folds = R.folds_for(args.campaign, split_type, labels)
        for set_name, drop in PEPTIDE_SETS.items():
            keep = [i for i, l in enumerate(labels) if l not in drop]
            for k, (split, held, tr, va) in enumerate(folds):
                tr = [i for i in tr if i in keep]
                va = [i for i in va if i in keep]
                folds_rec.append(dict(split_type=split_type, set=set_name, fold=k, split=split, heldout=held,
                                      train=[labels[i] for i in tr], val=[labels[i] for i in va]))
                n_va = len(va)*sc0.y.shape[1]
                tn = S.t_n(n_va)
                cands = [("inf", None)] + [(lam, fit_bv_uptake(H, A, e0["k"], W, sc0.M, sc0.T, sc0.y, sc0.sig,
                                                                rows=tr, mode=MODE, x0=x_def, l2=lam))
                                           for lam in LAMBDAS]
                for lam, fit in cands:
                    if fit is not None and not fit.success:
                        raise RuntimeError(f"{split_type}/{set_name}/fold {k}/lambda {lam}: {fit.message}")
                    bc, bh = (R.BC, R.BH) if fit is None else (fit.bc, fit.bh)
                    P = pred(bc, bh)
                    z_tr, z_va = zrows(P, tr), zrows(P, va)
                    r = dict(split_type=split_type, set=set_name, fold=k, split=split, heldout=held,
                             n_train_pep=len(tr), n_val_pep=len(va), lam=lam, bc=bc, bh=bh,
                             train_chi2_cell=float(np.mean(z_tr**2)), ho_chi2_cell=float(np.mean(z_va**2)),
                             ho_F=float(0.5*np.sum(z_va**2)), ho_n=n_va, t_n=tn,
                             ho_n_flags=int((np.abs(z_va) > tn).sum()), **S.gci_triple(z_va))
                    for ens, v in ens_in.items():          # own-ensemble p2 weights, same bc/bh
                        z_e = zrows(pred(bc, bh, v["h"], v["a"], v["p2"]), va)
                        r[f"ho_flags_{ens}"] = int((np.abs(z_e) > tn).sum())
                        r[f"ho_chi2_cell_{ens}"] = float(np.mean(z_e**2))
                    rows_c.append(r)
                print(f"[{split_type} {set_name} fold {k}] train {len(tr)} / held-out {len(va)} peptides done",
                      flush=True)
    cand = pd.DataFrame(rows_c)
    cand["lam_sort"] = cand["lam"].map(lambda v: np.inf if v == "inf" else float(v))

    picks = []
    for (st, s, k), g in cand.groupby(["split_type", "set", "fold"], sort=False):
        d = g.sort_values(["ho_n_flags", "ho_F", "lam_sort"]).iloc[0]
        c = g.sort_values(["ho_chi2_cell", "lam_sort"]).iloc[0]
        free = g[g["lam_sort"] == 0].iloc[0]
        dflt = g[g["lam_sort"] == np.inf].iloc[0]
        picks.append(dict(split_type=st, set=s, fold=k, heldout=d.heldout, D_lam=d.lam, D_bc=d.bc, D_bh=d.bh,
                          D_flags=d.ho_n_flags, D_ho_chi2=d.ho_chi2_cell, D_gci=d.gci_code, C_lam=c.lam, C_bc=c.bc,
                          C_bh=c.bh, C_ho_chi2=c.ho_chi2_cell, free_bc=free.bc, free_bh=free.bh,
                          free_flags=free.ho_n_flags, free_ho_chi2=free.ho_chi2_cell, default_flags=dflt.ho_n_flags,
                          default_ho_chi2=dflt.ho_chi2_cell, ho_n=d.ho_n, t_n=d.t_n))
    picks = pd.DataFrame(picks)
    summ = (picks.groupby(["split_type", "set"], sort=False)
            .agg(n_folds=("fold", "size"), D_bc_mean=("D_bc", "mean"), D_bc_sd=("D_bc", "std"),
                 D_bh_mean=("D_bh", "mean"), D_bh_sd=("D_bh", "std"), D_flags_sum=("D_flags", "sum"),
                 default_flags_sum=("default_flags", "sum"), free_flags_sum=("free_flags", "sum"),
                 D_ho_chi2_mean=("D_ho_chi2", "mean"), default_ho_chi2_mean=("default_ho_chi2", "mean"),
                 free_ho_chi2_mean=("free_ho_chi2", "mean"))
            .reset_index())
    cand.drop(columns="lam_sort").to_csv(out/"candidates.csv", index=False)
    picks.to_csv(out/"picks.csv", index=False)
    summ.to_csv(out/"summary.csv", index=False)
    (out/"folds.json").write_text(json.dumps(folds_rec, indent=2))
    (out/"settings.json").write_text(json.dumps(dict(
        campaign=str(args.campaign), p2=R.P2_VARIANT, p2_source_arm=R.P2_SOURCE_ARM, features_arm=ARM, mode=MODE,
        pool_mix=list(R.POOL_MIX), default=[R.BC, R.BH], lambdas=list(LAMBDAS) + ["inf (default itself)"],
        penalty="lambda * sum(((x - default)/default)^2) added to mean_train z^2", alpha=S.ALPHA,
        rule_D="fewest held-out Sidak flags, ties min 1/2 sum z^2 (no ESS filter; KL constant at fixed weights)",
        peptide_sets={k: list(v) for k, v in PEPTIDE_SETS.items()}), indent=2))
    write_md(out, picks, summ)
    make_figure(out, cand, picks, (R.BC, R.BH))
    print((out/"summary.md").read_text())


def write_md(out, picks, summ):
    f = lambda v: "default" if v == "inf" else f"{float(v):.3g}"
    L = ["# Cross-validated BV fit at pooled p2(p1)", "",
         "Rule D per fold (fewest held-out Šidák flags, then min ½Σz²); flags counted on the pooled prediction.", "",
         "## Fold means", "",
         "| split type | set | folds | bc (D) | bh (D) | flags D / default / free | held-out χ²/cell D / default / free |",
         "|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        L.append(f"| {r.split_type} | {r.set} | {r.n_folds} | {r.D_bc_mean:.3f} ± {r.D_bc_sd:.3f} | "
                 f"{r.D_bh_mean:.2f} ± {r.D_bh_sd:.2f} | {r.D_flags_sum} / {r.default_flags_sum} / {r.free_flags_sum} | "
                 f"{r.D_ho_chi2_mean:.2f} / {r.default_ho_chi2_mean:.2f} / {r.free_ho_chi2_mean:.2f} |")
    L += ["", "## Per fold", "",
          "| split type | set | fold | held-out | n cells (t_n) | D: λ, bc, bh, flags, χ², GCI | C: λ, bc, bh, χ² | "
          "free: bc, bh, flags, χ² | default: flags, χ² |", "|---|---|---|---|---|---|---|---|---|"]
    for r in picks.itertuples():
        L.append(f"| {r.split_type} | {r.set} | {r.fold} | {r.heldout} | {r.ho_n} ({r.t_n:.2f}) | {f(r.D_lam)}, "
                 f"{r.D_bc:.3f}, {r.D_bh:.2f}, {r.D_flags}, {r.D_ho_chi2:.2f}, {r.D_gci} | {f(r.C_lam)}, {r.C_bc:.3f}, "
                 f"{r.C_bh:.2f}, {r.C_ho_chi2:.2f} | {r.free_bc:.3f}, {r.free_bh:.2f}, {r.free_flags}, "
                 f"{r.free_ho_chi2:.2f} | {r.default_flags}, {r.default_ho_chi2:.2f} |")
    (out/"summary.md").write_text("\n".join(L)+"\n")


def make_figure(out, cand, picks, x0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(cand.groupby(["split_type", "set"], sort=False))
    fig, ax = plt.subplots(len(groups), 3, figsize=(16, 3.6*len(groups)), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for i, ((st, s), g) in enumerate(groups):
        fin = g[g["lam_sort"] < np.inf]
        lam_plot = fin["lam_sort"].replace(0, 1e-5)
        for k, gf in fin.groupby("fold"):
            x = lam_plot.loc[gf.index]
            p = picks[(picks.split_type == st) & (picks.set == s) & (picks.fold == k)].iloc[0]
            dflt = g[(g.fold == k) & (g.lam_sort == np.inf)].iloc[0]
            col = cmap(k)
            ax[i, 0].plot(x, gf["ho_n_flags"], "o-", ms=3, lw=1, color=col, label=f"fold {k}")
            ax[i, 0].axhline(dflt.ho_n_flags, color=col, ls=":", lw=0.8)
            ax[i, 1].plot(x, gf["ho_chi2_cell"], "o-", ms=3, lw=1, color=col)
            ax[i, 1].axhline(dflt.ho_chi2_cell, color=col, ls=":", lw=0.8)
            ax[i, 2].plot(gf["bc"], gf["bh"], "-", lw=1, color=col)
            ax[i, 2].plot(p.D_bc, p.D_bh, "*", ms=12, color=col, mec="k", mew=0.5)
            ax[i, 2].plot(p.free_bc, p.free_bh, "s", ms=5, color=col)
        ax[i, 2].plot(*x0, "o", color="0.2", ms=7, label="default 0.35 / 2.0")
        for j in (0, 1):
            ax[i, j].set_xscale("log")
            ax[i, j].set_xlabel("λ (λ = 0 drawn at 1e-5; dotted = default)")
        ax[i, 0].set(ylabel="held-out Šidák flags", title=f"{st} · {s}")
        ax[i, 1].set(ylabel="held-out χ²/cell")
        ax[i, 2].set(xlabel="bc", ylabel="bh", title="ridge path (■ free, ★ rule D)")
        ax[i, 0].legend(fontsize=7, ncol=2)
        ax[i, 2].legend(fontsize=7)
    fig.savefig(out/"bv_fit_p2_cv.png", dpi=130)


if __name__ == "__main__":
    main()
