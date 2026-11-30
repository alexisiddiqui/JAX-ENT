"""Fixed-weight BV fit (bc, bh) on MoPrP peptide uptake at the pooled p2 weights.

p2_ens (run_moprp_recipe_sidecars.py --phase p2-prior, <campaign>/p0/hierC_p2): mean over the 6 blocks folds of the
rule-D final picks of the p1-start arm with fixed offsets + the soft restraint (user, 2026-11-27).  Both ensembles
are pooled 50/50 (bv_calibration.pool_frames) and bc, bh are fitted by sigma-weighted least squares on the uptake
(bv_calibration.fit_bv_uptake), frame_uptake averaging, delta -3.300 and the PROPKA His64 offset theta held fixed
(the cal-poolhis-offset k_int).  Two peptide sets (user, 2026-11-27): all 14, and without 60-74 / 68-75.

NB: p2 inherits p1's leakage (p1 averages fits trained on every fold's held-out peptides), and the fit uses all
peptides: there is no held-out test here.

  python .../fit_moprp_bv_p2.py --campaign <abs campaign dir> --output-dir <dir>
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
        # library forward == the selection's verified forward (pred_general, replay-checked against the pipeline)
        gap = np.abs(bv_uptake(R.BC, R.BH, h, a, k, p2, sc.M, sc.T, MODE)
                     - sc.pred_general(p2, R.BC, R.BH, MODE, k=k)).max()
        if gap > 1e-10:
            raise ValueError(f"{ens}: library forward differs from the scorer by {gap}")
        ens_in[ens] = dict(sc=sc, h=h, a=a, k=k, p2=p2, rec=sc.recovery(p2), ESS=float(1/np.sum(p2**2)/len(p2)))
    e0, e1 = (ens_in[e] for e in R.ENSEMBLES)
    for key in ("k",):
        if not np.array_equal(e0[key], e1[key]):
            raise ValueError("k_int differs between ensembles: one pooled BV fit needs one k_int")
    sc0 = e0["sc"]
    for name in ("M", "y", "sig", "T"):
        if not np.array_equal(getattr(sc0, name), getattr(e1["sc"], name)):
            raise ValueError(f"{name} differs between ensembles")
    H, A, W = pool_frames([e0["h"], e1["h"]], [e0["a"], e1["a"]], [e0["p2"], e1["p2"]], mix=R.POOL_MIX)
    labels = list(sc0.labels)

    def chi2_rows(P, rows):
        z = (sc0.y[rows]-P[rows])/sc0.sig[rows]
        return float(np.mean(z**2))

    summary = dict(campaign=str(args.campaign), p2=R.P2_VARIANT, p2_source_arm=R.P2_SOURCE_ARM, features_arm=ARM,
                   mode=MODE, pool_mix=list(R.POOL_MIX), x0=[R.BC, R.BH],
                   ensembles={e: dict(recovery=v["rec"], ESS=v["ESS"]) for e, v in ens_in.items()}, fits={})
    per_pep = []
    for set_name, drop in PEPTIDE_SETS.items():
        rows = [i for i, l in enumerate(labels) if l not in drop]
        fit = fit_bv_uptake(H, A, e0["k"], W, sc0.M, sc0.T, sc0.y, sc0.sig, rows=rows, mode=MODE, x0=(R.BC, R.BH))
        if not fit.success:
            raise RuntimeError(f"{set_name}: {fit.message}")
        res = dict(bc=fit.bc, bh=fit.bh, se=fit.se.tolist(), se_scaled=fit.se_scaled.tolist(), corr=fit.corr,
                   chi2_cell_pooled=fit.chi2_cell, chi2_cell_pooled_start=fit.chi2_cell_start, n_cells=fit.n_cells,
                   nit=fit.nit, peptides=[labels[i] for i in rows], per_ensemble={})
        tn = S.t_n(fit.n_cells)          # Sidak threshold over the fitted cells (alpha S.ALPHA)
        res.update(t_n=tn, alpha=S.ALPHA)
        for ens, v in ens_in.items():
            P0 = bv_uptake(R.BC, R.BH, v["h"], v["a"], v["k"], v["p2"], sc0.M, sc0.T, MODE)
            P1 = bv_uptake(fit.bc, fit.bh, v["h"], v["a"], v["k"], v["p2"], sc0.M, sc0.T, MODE)
            Z0, Z1 = ((sc0.y-P)/sc0.sig for P in (P0, P1))
            res["per_ensemble"][ens] = dict(chi2_cell_start=chi2_rows(P0, rows), chi2_cell_fit=chi2_rows(P1, rows),
                                            chi2_cell_all14_fit=chi2_rows(P1, list(range(len(labels)))),
                                            flags_start=int((np.abs(Z0[rows]) > tn).sum()),
                                            flags_fit=int((np.abs(Z1[rows]) > tn).sum()))
            for i, l in enumerate(labels):
                z0 = (sc0.y[i]-P0[i])/sc0.sig[i]
                z1 = (sc0.y[i]-P1[i])/sc0.sig[i]
                per_pep.append(dict(set=set_name, ensemble=ens, peptide=l, in_fit=i in rows,
                                    chi2_start=float(np.mean(z0**2)), chi2_fit=float(np.mean(z1**2)),
                                    mean_z_start=float(z0.mean()), mean_z_fit=float(z1.mean()),
                                    flags_start=int((np.abs(z0) > tn).sum()), flags_fit=int((np.abs(z1) > tn).sum())))
        summary["fits"][set_name] = res
        print(f"[{set_name}] bc {fit.bc:.4f} ± {fit.se[0]:.4f}  bh {fit.bh:.4f} ± {fit.se[1]:.4f}  corr {fit.corr:+.3f}"
              f"  pooled chi2/cell {fit.chi2_cell_start:.3f} -> {fit.chi2_cell:.3f}  Sidak t_n {tn:.3f} flags "
              + ", ".join(f"{e} {r['flags_start']} -> {r['flags_fit']}" for e, r in res["per_ensemble"].items()),
              flush=True)

    # chi2/cell surface over (bc, bh) for the figure
    bcg, bhg = np.linspace(0.0, 0.8, 41), np.linspace(0.0, 4.0, 41)
    grids = {}
    for set_name, drop in PEPTIDE_SETS.items():
        rows = [i for i, l in enumerate(labels) if l not in drop]
        grids[set_name] = np.array([[chi2_rows(bv_uptake(b, c, H, A, e0["k"], W, sc0.M, sc0.T, MODE), rows)
                                     for b in bcg] for c in bhg])
    np.savez(out/"chi2_surface.npz", bc=bcg, bh=bhg, **grids)
    import pandas as pd
    pd.DataFrame(per_pep).to_csv(out/"per_peptide.csv", index=False)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    make_figure(out, summary, bcg, bhg, grids, pd.DataFrame(per_pep), (R.BC, R.BH))


def make_figure(out, summary, bcg, bhg, grids, pep, x0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = list(grids)
    fig, ax = plt.subplots(2, len(sets), figsize=(6*len(sets), 9), constrained_layout=True)
    for j, s in enumerate(sets):
        f = summary["fits"][s]
        G = grids[s]
        lev = np.min(G)+np.array([0.01, 0.03, 0.1, 0.3, 1, 3])
        cs = ax[0, j].contour(bcg, bhg, G, levels=lev, colors="0.4", linewidths=0.8)
        ax[0, j].clabel(cs, fmt="%.2f", fontsize=7)
        ax[0, j].plot(*x0, "o", color="0.2", label=f"start {x0[0]:.2f} / {x0[1]:.2f}")
        ax[0, j].errorbar(f["bc"], f["bh"], xerr=f["se"][0], yerr=f["se"][1], fmt="s", color="#1f6fb4",
                          label=f"fit {f['bc']:.3f} / {f['bh']:.3f}")
        ax[0, j].set(xlabel="bc", ylabel="bh", title=f"{s}: pooled χ²/cell {f['chi2_cell_pooled_start']:.2f} → "
                     f"{f['chi2_cell_pooled']:.2f}")
        ax[0, j].legend(fontsize=8, loc="upper right")
        d = pep[(pep["set"] == s)]
        labs = list(dict.fromkeys(d["peptide"]))
        x = np.arange(len(labs))
        for k, (ens, off) in enumerate(zip(dict.fromkeys(d["ensemble"]), (-0.2, 0.2))):
            e = d[d["ensemble"] == ens].set_index("peptide").loc[labs]
            ax[1, j].bar(x+off-0.09, e["chi2_start"], 0.18, color="0.75", label="start" if k == 0 else None)
            ax[1, j].bar(x+off+0.09, e["chi2_fit"], 0.18, color=("#1f6fb4", "#d9822b")[k], label=f"fit, {ens}")
        for i, l in enumerate(labs):
            if not d[d["peptide"] == l]["in_fit"].iloc[0]:
                ax[1, j].axvspan(i-0.5, i+0.5, color="0.92", zorder=0)
        ax[1, j].set_xticks(x, labs, rotation=60, fontsize=8)
        ax[1, j].set(ylabel="χ²/cell (own p2 weights)", title="per peptide (shaded: not in the fit)")
        ax[1, j].legend(fontsize=8)
    fig.savefig(out/"bv_fit_p2.png", dpi=150)


if __name__ == "__main__":
    main()
