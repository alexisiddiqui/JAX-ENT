"""Cross-validated forward-model fits on MoPrP peptide uptake at the pooled p2(p1) weights: BV only, rate offsets
only, and BV + offsets, rule-D selection per fold (user, 2026-11-27).

Weights: p2 (<campaign>/p0/hierC_p2), both ensembles pooled 50/50, held fixed; frame_uptake averaging; k_int = the
cal-poolhis-offset k_int (delta -3.300, PROPKA His64 theta +2.40 applied).  Parameters x = (bc, bh, o0, o1):
o0 = ln k offset on every residue (delta = -3.300 - o0), o1 = ln k offset on the His64 residues (theta = 2.40 + o1),
the runner's rate_offset_groups (as the online kof arms).  Models (free entries):
    bv         bc, bh            (o0 = o1 = 0)
    offset     o0, o1            (bc = 0.35, bh = 2.0)
    bv+offset  bc, bh, o0, o1
Per (model, split type, peptide set, fold): ridge fits on the TRAINING peptides (bv_calibration.fit_bv_offset_uptake),
    min mean_train z^2 + lambda * sum_free ((x - x0)/scale)^2,   x0 = (0.35, 2.0, 0, 0), scale = (0.35, 2.0, 1, 1)
(relative pull on bc/bh, ln-unit pull on the offsets) over lambda in {0, 1e-4 ... 1e3}, plus x0 itself.  Scored on the
HELD-OUT peptides (pooled prediction): Sidak flags (alpha 0.05, n = held-out cells), F = 1/2 sum z^2, GCI.  Rule D =
fewest flags, then min F (fixed weights: KL constant; no ESS filter).  Split types and peptide sets as
fit_moprp_bv_p2_cv.py (60-74 / 68-75 dropped from the same folds).  NB: p2 inherits p1's leakage.

  python .../fit_moprp_rate_models_p2_cv.py --campaign <abs campaign dir> --output-dir <dir>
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
ARM = "kl_hierCp1soft_p0_adam0.1_cal-poolhis-offset-frameuptake"     # poolhis features (k_int) + His64 groups
MODE = "frame_uptake"
PEPTIDE_SETS = {"all14": (), "x60-74_68-75": ("60-74", "68-75")}
SPLIT_TYPES = ("blocks", "sequence_cluster_stratified", "stratified_pairs", "sequence_cluster_pairs")
MODELS = {"bv": (True, True, False, False), "offset": (False, False, True, True),
          "bv+offset": (True, True, True, True)}
LAMBDAS = (0.0, *np.logspace(-4, 3, 15).tolist())          # + x0 itself (lambda = inf)
PARAMS = ("bc", "bh", "o0", "o1")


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
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_offset_uptake, pool_frames
    from jaxent.src.models.HDX.BV.features import BV_input_features
    import pandas as pd
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    ens_in, groups = {}, {}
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
        groups[ens] = R.rate_offset_groups(spec)
        ens_in[ens] = dict(sc=sc, h=h, a=a, k=k, p2=p2)
    e0, e1 = (ens_in[e] for e in R.ENSEMBLES)
    if not np.array_equal(e0["k"], e1["k"]) or not np.array_equal(*groups.values()):
        raise ValueError("k_int / His64 groups differ between ensembles: one pooled fit needs one of each")
    G = groups[R.ENSEMBLES[0]]
    sc0 = e0["sc"]
    for name in ("M", "y", "sig", "T"):
        if not np.array_equal(getattr(sc0, name), getattr(e1["sc"], name)):
            raise ValueError(f"{name} differs between ensembles")
    H, A, W = pool_frames([e0["h"], e1["h"]], [e0["a"], e1["a"]], [e0["p2"], e1["p2"]], mix=R.POOL_MIX)
    labels = list(sc0.labels)
    x0 = np.array([R.BC, R.BH, 0.0, 0.0])
    print(f"His64 offset group: {int(G[:, 1].sum())} residues", flush=True)

    def pred(x, h=H, a=A, w=W):
        return bv_uptake(x[0], x[1], h, a, e0["k"], w, sc0.M, sc0.T, MODE, rate_offset_groups=G, log_k_offsets=x[2:])

    def zrows(P, rows):
        return ((sc0.y[rows]-P[rows])/sc0.sig[rows]).ravel()

    rows_c = []
    for model, free in MODELS.items():
        for split_type in SPLIT_TYPES:
            folds = R.folds_for(args.campaign, split_type, labels)
            for set_name, drop in PEPTIDE_SETS.items():
                keep = [i for i, l in enumerate(labels) if l not in drop]
                for k, (split, held, tr, va) in enumerate(folds):
                    tr = [i for i in tr if i in keep]
                    va = [i for i in va if i in keep]
                    n_va = len(va)*sc0.y.shape[1]
                    tn = S.t_n(n_va)
                    cands = [("inf", x0)]
                    for lam in LAMBDAS:
                        fit = fit_bv_offset_uptake(H, A, e0["k"], W, sc0.M, sc0.T, sc0.y, sc0.sig, G, x0=x0,
                                                   free=free, rows=tr, mode=MODE, l2=lam)
                        if not fit.success:
                            raise RuntimeError(f"{model}/{split_type}/{set_name}/fold {k}/lambda {lam}: {fit.message}")
                        cands.append((lam, fit.x))
                    for lam, x in cands:
                        P = pred(x)
                        z_tr, z_va = zrows(P, tr), zrows(P, va)
                        r = dict(model=model, split_type=split_type, set=set_name, fold=k, split=split, heldout=held,
                                 val=",".join(labels[i] for i in va), n_train_pep=len(tr), n_val_pep=len(va), lam=lam,
                                 **dict(zip(PARAMS, map(float, x))),
                                 train_chi2_cell=float(np.mean(z_tr**2)), ho_chi2_cell=float(np.mean(z_va**2)),
                                 ho_F=float(0.5*np.sum(z_va**2)), ho_n=n_va, t_n=tn,
                                 ho_n_flags=int((np.abs(z_va) > tn).sum()), **S.gci_triple(z_va))
                        for ens, v in ens_in.items():
                            z_e = zrows(pred(x, v["h"], v["a"], v["p2"]), va)
                            r[f"ho_flags_{ens}"] = int((np.abs(z_e) > tn).sum())
                            r[f"ho_chi2_cell_{ens}"] = float(np.mean(z_e**2))
                        rows_c.append(r)
            print(f"[{model}] {split_type} done", flush=True)
    cand = pd.DataFrame(rows_c)
    cand["lam_sort"] = cand["lam"].map(lambda v: np.inf if v == "inf" else float(v))

    picks = []
    keys = ["model", "split_type", "set", "fold"]
    for key, g in cand.groupby(keys, sort=False):
        d = g.sort_values(["ho_n_flags", "ho_F", "lam_sort"]).iloc[0]
        free = g[g["lam_sort"] == 0].iloc[0]
        dflt = g[g["lam_sort"] == np.inf].iloc[0]
        picks.append(dict(zip(keys, key), val=d.val, ho_n=d.ho_n, t_n=d.t_n, D_lam=d.lam,
                          **{f"D_{p}": d[p] for p in PARAMS}, D_flags=d.ho_n_flags, D_ho_chi2=d.ho_chi2_cell,
                          D_gci=d.gci_code, **{f"free_{p}": free[p] for p in PARAMS}, free_flags=free.ho_n_flags,
                          free_ho_chi2=free.ho_chi2_cell, default_flags=dflt.ho_n_flags,
                          default_ho_chi2=dflt.ho_chi2_cell))
    picks = pd.DataFrame(picks)
    agg = dict(n_folds=("fold", "size"))
    for p in PARAMS:
        agg[f"D_{p}_mean"], agg[f"D_{p}_sd"] = (f"D_{p}", "mean"), (f"D_{p}", "std")
    agg.update(D_flags_sum=("D_flags", "sum"), default_flags_sum=("default_flags", "sum"),
               free_flags_sum=("free_flags", "sum"), D_ho_chi2_mean=("D_ho_chi2", "mean"),
               default_ho_chi2_mean=("default_ho_chi2", "mean"), free_ho_chi2_mean=("free_ho_chi2", "mean"))
    summ = picks.groupby(["model", "split_type", "set"], sort=False).agg(**agg).reset_index()
    cand.drop(columns="lam_sort").to_csv(out/"candidates.csv", index=False)
    picks.to_csv(out/"picks.csv", index=False)
    summ.to_csv(out/"summary.csv", index=False)
    (out/"settings.json").write_text(json.dumps(dict(
        campaign=str(args.campaign), p2=R.P2_VARIANT, p2_source_arm=R.P2_SOURCE_ARM, features_arm=ARM, mode=MODE,
        pool_mix=list(R.POOL_MIX), x0=x0.tolist(), scale=[R.BC, R.BH, 1.0, 1.0],
        models={m: [p for p, f in zip(PARAMS, fr) if f] for m, fr in MODELS.items()},
        his64_residues=int(G[:, 1].sum()), lambdas=list(LAMBDAS) + ["inf (x0 itself)"], alpha=S.ALPHA,
        rule_D="fewest held-out Sidak flags, then min 1/2 sum z^2 (no ESS filter)",
        peptide_sets={k: list(v) for k, v in PEPTIDE_SETS.items()}), indent=2))
    write_md(out, picks, summ)
    make_figure(out, cand)
    print((out/"summary.md").read_text())


def write_md(out, picks, summ):
    pm = lambda r, p: f"{getattr(r, f'D_{p}_mean'):.3f} ± {getattr(r, f'D_{p}_sd'):.3f}"
    L = ["# Cross-validated forward-model fits at pooled p2(p1)", "",
         "Fold means of the rule-D picks (fewest held-out Šidák flags, then min ½Σz²). Flags summed over folds, χ²/cell "
         "averaged. 'default' = bc 0.35, bh 2.0, o0 = o1 = 0; 'free' = λ = 0. o0: δ = −3.300 − o0; o1: θ = 2.40 + o1.",
         "", "| model | split | set | folds | bc | bh | o0 | o1 | held-out flags: pick / default / free | "
         "held-out χ²/cell: pick / default / free |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        L.append(f"| {r.model} | {r.split_type} | {r.set} | {r.n_folds} | {pm(r, 'bc')} | {pm(r, 'bh')} | "
                 f"{pm(r, 'o0')} | {pm(r, 'o1')} | {r.D_flags_sum} / {r.default_flags_sum} / {r.free_flags_sum} | "
                 f"{r.D_ho_chi2_mean:.2f} / {r.default_ho_chi2_mean:.2f} / {r.free_ho_chi2_mean:.2f} |")
    L += ["", "## Per fold", "", "| model | split | set | fold | held-out peptides | λ | bc | bh | o0 | o1 | flags (n, t_n) | "
          "χ²/cell | GCI | free: bc, bh, o0, o1, flags, χ² | default: flags, χ² |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lam = lambda v: "default" if v == "inf" else f"{float(v):.3g}"
    for r in picks.itertuples():
        L.append(f"| {r.model} | {r.split_type} | {r.set} | {r.fold} | {r.val} | {lam(r.D_lam)} | {r.D_bc:.3f} | "
                 f"{r.D_bh:.2f} | {r.D_o0:+.2f} | {r.D_o1:+.2f} | {r.D_flags} ({r.ho_n}, {r.t_n:.2f}) | "
                 f"{r.D_ho_chi2:.2f} | {r.D_gci} | {r.free_bc:.3f}, {r.free_bh:.2f}, {r.free_o0:+.2f}, "
                 f"{r.free_o1:+.2f}, {r.free_flags}, {r.free_ho_chi2:.2f} | {r.default_flags}, {r.default_ho_chi2:.2f} |")
    (out/"summary.md").write_text("\n".join(L)+"\n")


def make_figure(out, cand):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(cand["model"]))
    groups = list(cand.groupby(["split_type", "set"], sort=False))
    fig, ax = plt.subplots(len(groups), 2*len(models), figsize=(5*len(models)*2/1.6, 3.2*len(groups)),
                           constrained_layout=True, squeeze=False)
    cmap = plt.get_cmap("tab10")
    for i, ((st, s), g) in enumerate(groups):
        for j, m in enumerate(models):
            gm = g[(g.model == m) & (g.lam_sort < np.inf)]
            for k, gf in gm.groupby("fold"):
                x = gf["lam_sort"].replace(0, 1e-5)
                dflt = g[(g.model == m) & (g.fold == k) & (g.lam_sort == np.inf)].iloc[0]
                ax[i, 2*j].plot(x, gf["ho_n_flags"], "o-", ms=2.5, lw=1, color=cmap(k), label=f"fold {k}")
                ax[i, 2*j].axhline(dflt.ho_n_flags, color=cmap(k), ls=":", lw=0.8)
                ax[i, 2*j+1].plot(x, gf["ho_chi2_cell"], "o-", ms=2.5, lw=1, color=cmap(k))
                ax[i, 2*j+1].axhline(dflt.ho_chi2_cell, color=cmap(k), ls=":", lw=0.8)
            ax[i, 2*j].set(xscale="log", ylabel="held-out flags", title=f"{m} · {st} · {s}")
            ax[i, 2*j+1].set(xscale="log", ylabel="held-out χ²/cell", title=f"{m}")
            if i == len(groups)-1:
                ax[i, 2*j].set_xlabel("λ (0 at 1e-5; dotted = default)")
                ax[i, 2*j+1].set_xlabel("λ")
        ax[i, 0].legend(fontsize=6, ncol=2)
    fig.savefig(out/"rate_models_p2_cv.png", dpi=110)


if __name__ == "__main__":
    main()
