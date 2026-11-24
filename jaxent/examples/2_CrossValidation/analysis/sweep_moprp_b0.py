#!/usr/bin/env python3
"""Held-out fit vs the global BV offset b0 at fixed frame weights  (2026-11-23).

Diagnostic for docs/moprp_bv_prior_20261116 section 14: how far is the median-calibrated pooled b0 (cal-pool-offset,
delta -3.300) from the b0 the uptake data prefer?  No refits.  For each ensemble, with the arm's frame weights held
fixed, delta is stepped over a grid; k_int*exp(-delta) and every residue's frame rates scale by exp(-(delta-delta0)).
Scored exactly as select_moprp_recipe_sidecars.py scores (Scorer folds, --score-exclude xa2C, i.e. the 12 kept
peptides): held-out chi2/cell = mean z^2 over the fold's validation cells, averaged over the 6 block folds; also the
all-cell chi2/cell over the 12 peptides.

Weights:
  p0          the arm's hierC p0 (does not depend on any fit)
  reweighted  rule-D final picks of the arm from --run, averaged over folds (fitted at delta0, so conditional on it)

Not a way to set b0: choosing delta by chi2 fits it to the uptake data (step 3, online BV fitting).

  python jaxent/examples/2_CrossValidation/analysis/sweep_moprp_b0.py --campaign <ABS campaign> \
      --run <selection dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_moprp_peptide_push as DIAG  # noqa: E402
from fit_moprp_his_offset import averaged_pick_weights  # noqa: E402

SEL, R = DIAG.SEL, DIAG.R


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaign", type=Path, required=True, help="ABSOLUTE campaign path (run specs store it)")
    ap.add_argument("--run", type=Path, required=True, help="selection run directory (selection.csv)")
    ap.add_argument("--arm", default="kl_hierCsoft_p0_adam0.1_cal-pool-offset-frameuptake_xa2C")
    ap.add_argument("--grid", default="-4.0,-1.5,0.01", help="delta start,stop,step")
    ap.add_argument("--out", type=Path, default=HERE/"_moprp_b0_sweep_20261123")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lo, hi, st = (float(x) for x in args.grid.split(","))
    grid = np.round(np.arange(lo, hi+st/2, st), 6)
    priors = json.loads((args.campaign/"bv_priors.json").read_text())["priors"]
    src = R.arm_settings(args.arm)["bv_prior"]
    sel = pd.read_csv(args.run/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    refs = {"pooled p0, without 60-75 (current)": priors["cal-pool-offset"][R.ENSEMBLES[0]]["frame_uptake"]["delta"]}
    rows = []
    for ens in R.ENSEMBLES:
        refs[f"per-ensemble uniform, {ens}"] = priors["cal-ens-offset"][ens]["frame_uptake"]["delta"]
        d0 = priors[f"cal-{src[0]}-{src[1]}"][ens]["frame_uptake"]["delta"]
        sc = SEL.Scorer(args.campaign, ens, score_exclude=("xa2C",))
        pb = DIAG.Problem(sc, args.arm)
        w_rw, _ = averaged_pick_weights(sc, pb, sel, args.arm)
        keep = [i for i in range(len(sc.labels)) if i not in sc.score_drop]
        folds = [[i for i in va if i not in sc.score_drop] for _, _, _, va in sc.folds]
        for wname, w in (("p0", pb.p0), ("reweighted", w_rw)):
            for d in grid:
                K = pb.Kr*np.exp(-(d-d0))
                P = sc.M@(1-np.einsum("rft,f->rt", np.exp(-K[:, :, None]*sc.T[None, None, :]), w))
                z2 = ((sc.y-P)/sc.sig)**2
                rows.append(dict(ensemble=ens, weights=wname, delta=float(d),
                                 ho_chi2=float(np.mean([z2[va].mean() for va in folds])),
                                 all_chi2=float(z2[keep].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(args.out/"b0_sweep.csv", index=False)
    best = (df.loc[df.groupby(["ensemble", "weights"]).ho_chi2.idxmin(), ["ensemble", "weights", "delta", "ho_chi2"]]
            .rename(columns={"delta": "delta_best_ho", "ho_chi2": "ho_chi2_best"}))
    best["delta_best_all"] = df.loc[df.groupby(["ensemble", "weights"]).all_chi2.idxmin(), "delta"].to_numpy()
    at = lambda e, wn, d: float(np.interp(d, *df[(df.ensemble == e) & (df.weights == wn)][["delta", "ho_chi2"]]
                                          .to_numpy().T))
    for name, d in refs.items():
        best[f"ho_at {name} ({d:+.3f})"] = [at(e, wn, d) for e, wn in zip(best.ensemble, best.weights)]
    best.to_csv(args.out/"b0_best.csv", index=False)
    print(best.round(3).T.to_string())
    (args.out/"run.json").write_text(json.dumps(dict(campaign=str(args.campaign), run=str(args.run), arm=args.arm,
                                                     grid=args.grid, refs=refs), indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cols = {"AF2_MSAss": "#0072B2", "AF2_filtered": "#E69F00"}
    for a, wn in zip(ax, ("p0", "reweighted")):
        for e in R.ENSEMBLES:
            s = df[(df.ensemble == e) & (df.weights == wn)]
            a.plot(s.delta, s.ho_chi2, color=cols[e], lw=2, label=f"{e}, held-out")
            a.plot(s.delta, s.all_chi2, color=cols[e], lw=1, ls="--", label=f"{e}, all 12 peptides")
        for name, d in refs.items():
            ls = "-" if "current" in name else ":"
            a.axvline(d, color="#52514e", lw=0.9, ls=ls)
        a.set_title(f"{wn} weights")
        a.set_xlabel("b0 = δ (ln k offset, k_int·e^{−δ})")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("χ²/cell (12 kept peptides)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"b0 sweep at fixed weights ({args.arm}); solid grey = pooled b0, dotted = per-ensemble uniform b0",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out/"b0_sweep.png", dpi=150)


if __name__ == "__main__":
    main()
