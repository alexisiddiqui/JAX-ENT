#!/usr/bin/env python3
"""Sensitivity test: free fits with and without peptides 60-74 / 68-75 in training  (2026-11-20).

Reads the selection run of select_moprp_recipe_sidecars.py --score-exclude xa2C over the arms
  <base>_cal-ens-offset-frameuptake        (all 14 peptides in training; scored on the 12 kept peptides)
  <base>_cal-ens-offset-frameuptake_xa2C   (60-74 and 68-75 out of training and validation)
for base in kl_hierC_p0_adam0.1, kl_hierB_p0_adam0.1, kl_hierQ70_p0_adam0.1 (KL(w||p0), start p0) and kl_u_adam0.1
(KL(w||uniform), start uniform; no dG information).  Rule-D picks, pool 'final', as plot_moprp_p0_effect.py.
Held-out chi2 and flags are on the 12 kept peptides for both; ex_chi2 is the mean z^2 of the two dropped peptides
(all 30 cells) under each pick.  Writes summary_xa2C.csv and xa2C_effect.png into the selection directory.

  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_xa2C.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
CAL = "_cal-ens-offset-frameuptake"
BASES = (("hierC p0", "kl_hierC_p0_adam0.1"), ("hierB p0", "kl_hierB_p0_adam0.1"),
         ("hierQ70 p0", "kl_hierQ70_p0_adam0.1"), ("uniform\n(no ΔG)", "kl_u_adam0.1"))
ENSEMBLES = ("AF2_MSAss", "AF2_filtered")
STAGE = {"prior": ("#b4b2a9", "o", "start (p0 / uniform)"), "full": ("#0072B2", "o", "fit, all 14 peptides"),
         "xa2C": ("#D55E00", "s", "fit without 60-74, 68-75")}
ROWS = (("d_ho_chi2", "Δ held-out χ² vs start\n(12 kept peptides; per fold)"),
        ("rec", "recovery"), ("PUF1", "PUF1 (%)"), ("PUF2all", "PUF2 + PUF2-like (%)"),
        ("ESS", "ESS (fraction)"), ("ex_chi2", "dropped peptides' mean z²\n(60-74, 68-75)"))


def load(run):
    sel = pd.read_csv(run/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")].copy()
    cand = pd.read_csv(run/"candidates.csv")
    prior = cand[cand.kind == "prior"].copy()
    rows = []
    for label, base in BASES:
        for stage, arm, df in (("prior", base+CAL, prior), ("full", base+CAL, sel), ("xa2C", base+CAL+"_xa2C", sel)):
            g = df[df.arm == arm]
            for _, r in g.iterrows():
                rows.append(dict(ensemble=r.ensemble, group=label, stage=stage, fold=int(r.split_idx),
                                 ho_chi2=r.ho_chi2, flags=r.ho_n_flags, rec=r.rec, rec_cum=r.rec_cum, ESS=r.ESS,
                                 Folded=100*r.pop_Folded, PUF1=100*r.pop_PUF1, PUF2=100*r.pop_PUF2,
                                 PUF2like=100*r["pop_PUF2-like"], PUF3u=100*(r.pop_PUF3+r.pop_unfolded),
                                 PUF2all=100*(r.pop_PUF2+r["pop_PUF2-like"]), ex_chi2=r.ex_chi2, S=r.S,
                                 KL_w_p0=r.KL_w_p0, KL_w_u=r.KL_w_u, n_cells=r.ho_n_cells,
                                 replay=r.get("replay_rel_err", np.nan)))
    d = pd.DataFrame(rows)
    start = d[d.stage == "prior"].set_index(["ensemble", "group", "fold"]).ho_chi2
    d["d_ho_chi2"] = d.ho_chi2.values-start.loc[list(zip(d.ensemble, d.group, d.fold))].values
    return d


def figure(d, out):
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(12, 2.6*len(ROWS)), sharex=True)
    tg = json.loads((HERE/"state_ratios.json").read_text())["fractional_populations"]
    target = {"PUF1": 100*tg["PUF1"]["fraction"], "PUF2all": 100*tg["PUF2"]["fraction"]}
    for c, ens in enumerate(ENSEMBLES):
        g = d[d.ensemble == ens]
        for r, (col, ylabel) in enumerate(ROWS):
            ax = axes[r, c]
            for x, (label, _) in enumerate(BASES):
                for dx, stage in zip((-0.25, 0, 0.25), STAGE):
                    v = g[(g.group == label) & (g.stage == stage)][col].dropna()
                    if v.empty:
                        continue
                    colour, mark, _ = STAGE[stage]
                    ax.plot(np.full(len(v), x+dx)+np.linspace(-0.05, 0.05, len(v)), v, mark, ms=3.5, color=colour,
                            alpha=0.45, mew=0)
                    ax.plot(x+dx, v.mean(), mark, ms=9, color=colour, mec="white", mew=1)
            if col in target:
                ax.axhline(target[col], color="#52514e", lw=0.8, ls="--")
            if col == "d_ho_chi2":
                ax.axhline(0, color="#52514e", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if r == 0:
                ax.set_title(ens, fontsize=11)
        axes[-1, c].set_xticks(range(len(BASES)), [b[0] for b in BASES])
    handles = [Line2D([], [], ls="", marker=m, color=col, ms=8, label=lab) for col, m, lab in STAGE.values()]
    handles.append(Line2D([], [], color="#52514e", ls="--", lw=0.8, label="two-state target"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Sensitivity: rule-D picks with and without peptides 60-74 / 68-75 in training "
                 "(large markers: fold means; small: folds)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(out/"xa2C_effect.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=HERE/"_moprp_xa2C_20261120")
    args = ap.parse_args()
    d = load(args.run)
    d.to_csv(args.run/"summary_xa2C.csv", index=False)
    cols = ["ho_chi2", "d_ho_chi2", "flags", "rec", "rec_cum", "ESS", "Folded", "PUF1", "PUF2", "PUF2like", "PUF3u",
            "ex_chi2", "S", "KL_w_p0", "replay"]
    order = {s: i for i, s in enumerate(STAGE)}
    m = d.groupby(["ensemble", "group", "stage"])[cols].mean().reset_index()
    m = m.sort_values(["ensemble", "group", "stage"], key=lambda s: s.map(order) if s.name == "stage" else s)
    print(m.round(3).to_string(index=False))
    figure(d, args.run)


if __name__ == "__main__":
    main()
