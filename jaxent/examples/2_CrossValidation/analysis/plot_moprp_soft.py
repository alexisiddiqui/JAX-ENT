#!/usr/bin/env python3
"""Soft level restraint vs free and fixed-shell fits, per p0 variant  (2026-11-21).

Reads one selection run of select_moprp_recipe_sidecars.py (all 14 peptides scored) over
  kl_<v>_p0_adam0.1          KL(w||p0_v), start p0_v                         (free)
  kl_<v>fix_p0_adam0.1       same, level (shell) masses held at p0           (fixed shells)
  kl_<v>soft_p0_adam0.1      KL(w||p0_v) + level restraint, start p0_v      (soft + p0)
  kl_<v>soft_u_adam0.1       KL(w||uniform) + level restraint, start uniform (soft + uniform)
  kl_u_adam0.1               KL(w||uniform), start uniform                    (no dG information)
all _cal-ens-offset-frameuptake; restraint = measured dG_op +- sigma for the PUF1-type (2.16 +- 0.2) and PUF2-type
(3.03 +- 0.5 kcal/mol) levels.  Rule-D picks, pool 'final'.  Δ held-out χ² is per fold against the p0_v start (the
uniform start for the uniform column).  Writes summary_<layout>.csv and <layout>_effect.png into the run directory.
--layout xa2C compares soft + KL(w||uniform) with and without 60-74 / 68-75 (selection run with --score-exclude xa2C);
--layout xa2C_p0: both soft pairings and free KL(w||p0), with and without 60-74 / 68-75 (hue = pairing, marker =
peptide set).

  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_soft.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fitting"/"jaxENT"))
import run_moprp_recipe_sidecars as R  # noqa: E402

CAL = "_cal-ens-offset-frameuptake"
ENSEMBLES = ("AF2_MSAss", "AF2_filtered")
GROUPS = ("hierC", "hierB", "hierQ70", "uniform")
X = CAL+"_xa2C"
# layout -> stage: (arm for a p0-variant column, arm for the uniform column, colour, marker, legend); "start" is the
# prior candidate of the column's first arm (p0_v, or uniform).  Arm patterns are formatted with v = variant.
LAYOUTS = {
    "soft": {"start": ("kl_{v}_p0_adam0.1"+CAL, "kl_u_adam0.1"+CAL, "#b4b2a9", "o", "start (p0 / uniform)"),
             "free": ("kl_{v}_p0_adam0.1"+CAL, "kl_u_adam0.1"+CAL, "#0072B2", "o",
                      "free: KL(w‖p0)  [uniform column: KL(w‖uniform), no ΔG]"),
             "fixed": ("kl_{v}fix_p0_adam0.1"+CAL, None, "#52514e", "D", "fixed shells"),
             "soft_p0": ("kl_{v}soft_p0_adam0.1"+CAL, None, "#E69F00", "s", "soft restraint + KL(w‖p0)"),
             "soft_u": ("kl_{v}soft_u_adam0.1"+CAL, None, "#D55E00", "^", "soft restraint + KL(w‖uniform)")},
    "xa2C": {"start": ("kl_{v}_p0_adam0.1"+X, "kl_u_adam0.1"+X, "#b4b2a9", "o", "start (p0 / uniform)"),
             "free_x": ("kl_{v}_p0_adam0.1"+X, "kl_u_adam0.1"+X, "#0072B2", "o",
                        "free KL(w‖p0), without 60-74/68-75  [uniform column: KL(w‖uniform)]"),
             "soft_p0": ("kl_{v}soft_p0_adam0.1"+CAL, None, "#E69F00", "s", "soft + KL(w‖p0), all peptides"),
             "soft_u": ("kl_{v}soft_u_adam0.1"+CAL, "kl_u_adam0.1"+CAL, "#CC79A7", "^",
                        "soft + KL(w‖uniform), all peptides  [uniform column: KL(w‖uniform), all]"),
             "soft_u_x": ("kl_{v}soft_u_adam0.1"+X, None, "#D55E00", "v",
                          "soft + KL(w‖uniform), without 60-74/68-75")}}
# xa2C_p0: both soft pairings and the free KL(w||p0) fit, with and without 60-74 / 68-75.  Hue = constraint + KL
# pairing, marker = peptide set (o: all 14 in the fit, ^: 60-74 / 68-75 left out).  The uniform column's fits have
# no dG information (KL(w||uniform) only) and take their own hue (6th tuple element).  Legend from LEGENDS.
P_FREE, P_SOFT_P0, P_SOFT_U, P_U, P_START = "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#b4b2a9"
M_ALL, M_X = "o", "^"
LAYOUTS["xa2C_p0"] = {
    "start": ("kl_{v}_p0_adam0.1"+X, "kl_u_adam0.1"+X, P_START, "o", "start (p0 / uniform)"),
    "free_x": ("kl_{v}_p0_adam0.1"+X, "kl_u_adam0.1"+X, P_FREE, M_X, "", P_U),
    "soft_p0": ("kl_{v}soft_p0_adam0.1"+CAL, None, P_SOFT_P0, M_ALL, ""),
    "soft_p0_x": ("kl_{v}soft_p0_adam0.1"+X, None, P_SOFT_P0, M_X, ""),
    "soft_u": ("kl_{v}soft_u_adam0.1"+CAL, "kl_u_adam0.1"+CAL, P_SOFT_U, M_ALL, "", P_U),
    "soft_u_x": ("kl_{v}soft_u_adam0.1"+X, None, P_SOFT_U, M_X, "")}
LEGENDS = {"xa2C_p0": {"hue": ((P_START, "start: p0 (uniform column: uniform)"),
                               (P_FREE, "free: KL(w‖p0), no restraint"),
                               (P_SOFT_P0, "soft ΔG restraint + KL(w‖p0)"),
                               (P_SOFT_U, "soft ΔG restraint + KL(w‖uniform)"),
                               (P_U, "KL(w‖uniform), no ΔG (uniform column)")),
                       "marker": ((M_ALL, "all 14 peptides in the fit"),
                                  (M_X, "60-74 / 68-75 left out of the fit"))}}
TITLES = {"soft": "Soft ΔG level restraint vs free and fixed-shell fits",
          "xa2C": "Soft ΔG restraint + KL(w‖uniform) with and without 60-74 / 68-75 (12 peptides scored)",
          "xa2C_p0": "Soft ΔG restraint, both pairings, with and without 60-74 / 68-75 (12 peptides scored)"}
STAGES = LAYOUTS["soft"]
ROWS = (("d_ho_chi2", "Δ held-out χ² vs start\n(per fold)"), ("rec", "recovery"), ("PUF1", "PUF1 (%)"),
        ("PUF2all", "PUF2 + PUF2-like (%)"), ("dG_PUF1type", "ΔG PUF1-type level\n(kcal/mol)"),
        ("dG_PUF2type", "ΔG PUF2-type level\n(kcal/mol)"), ("ESS", "ESS (fraction)"))


CAL_SOURCE = "ens"      # --cal: BV offset source of every arm (ens: per ensemble; single: MoPrP_max_plddt_4334.pdb)


def stage_arms(group):
    col = 1 if group == "uniform" else 0
    return {k: v[col].format(v=group).replace("_cal-ens-", f"_cal-{CAL_SOURCE}-") for k, v in STAGES.items()
            if v[col] is not None}


def load(run):
    sel = pd.read_csv(run/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    cand = pd.read_csv(run/"candidates.csv")
    prior = cand[cand.kind == "prior"]
    rows = []
    for group in GROUPS:
        for stage, arm in stage_arms(group).items():
            g = (prior if stage == "start" else sel)
            g = g[g.arm == arm]
            for _, r in g.iterrows():
                rows.append(dict(ensemble=r.ensemble, group=group, stage=stage, fold=int(r.split_idx), arm=arm,
                                 ho_chi2=r.ho_chi2, flags=r.ho_n_flags, rec=r.rec, rec_cum=r.rec_cum, ESS=r.ESS,
                                 Folded=100*r.pop_Folded, PUF1=100*r.pop_PUF1, PUF2=100*r.pop_PUF2,
                                 PUF2like=100*r["pop_PUF2-like"], PUF3u=100*(r.pop_PUF3+r.pop_unfolded),
                                 PUF2all=100*(r.pop_PUF2+r["pop_PUF2-like"]), dG_PUF1type=r.dG_PUF1type,
                                 dG_PUF2type=r.dG_PUF2type, soft_pen=r.soft_pen, S=r.S, KL_w_u=r.KL_w_u,
                                 KL_w_p0=r.KL_w_p0, replay=r.get("replay_rel_err", np.nan)))
    d = pd.DataFrame(rows)
    ref = d[d.stage == "start"].set_index(["ensemble", "group", "fold"]).ho_chi2
    d["d_ho_chi2"] = d.ho_chi2.values-ref.loc[list(zip(d.ensemble, d.group, d.fold))].values
    return d


def figure(d, out):
    tg = json.loads((HERE/"state_ratios.json").read_text())["fractional_populations"]
    hline = {"PUF1": 100*tg["PUF1"]["fraction"], "PUF2all": 100*tg["PUF2"]["fraction"]}
    meta = json.loads((R.P0_HIERARCHY/"p0_hierarchy.json").read_text())
    t = dict(zip(meta["level_names"], meta["level_targets"]))
    band = {f"dG_{k.replace('-', '')}": (-R.RT_KCAL*np.log(t[k]/(1-t[k])), s) for k, s in R.LEVEL_DG_SIGMA.items()}
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(13, 2.5*len(ROWS)), sharex=True)
    offs = np.linspace(-0.33, 0.33, len(STAGES))
    for c, ens in enumerate(ENSEMBLES):
        g = d[d.ensemble == ens]
        for r, (col, ylabel) in enumerate(ROWS):
            ax = axes[r, c]
            if col in band:
                mu, s = band[col]
                ax.axhspan(mu-s, mu+s, color="#f0efeb", lw=0)
                ax.axhline(mu, color="#52514e", lw=0.8, ls="--")
            if col in hline:
                ax.axhline(hline[col], color="#52514e", lw=0.8, ls="--")
            if col == "d_ho_chi2":
                ax.axhline(0, color="#52514e", lw=0.8)
            if col == "rec":            # p0_v recovery (the variant's start) across its group, for comparison
                for x, group in enumerate(g for g in GROUPS if g != "uniform"):
                    p0 = g[(g.group == group) & (g.stage == "start")].rec.mean()
                    ax.hlines(p0, x-0.45, x+0.45, color="#52514e", lw=1, ls=":")
                    ax.annotate(f"p0 {p0:.1f}", (x-0.45, p0), xytext=(0, 3), textcoords="offset points",
                                fontsize=7, color="#52514e")
            for x, group in enumerate(GROUPS):
                for stage in (s for s in STAGES if s in stage_arms(group)):
                    xx = x+offs[list(STAGES).index(stage)]
                    v = g[(g.group == group) & (g.stage == stage)][col].dropna()
                    if v.empty:
                        continue
                    spec = STAGES[stage]
                    colour, mark = spec[2], spec[3]
                    if group == "uniform" and len(spec) > 5:
                        colour = spec[5]
                    ax.plot(np.full(len(v), xx), v, mark, ms=3.5, color=colour, alpha=0.4, mew=0)
                    ax.plot(xx, v.mean(), mark, ms=8.5, color=colour, mec="white", mew=1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if r == 0:
                ax.set_title(ens, fontsize=11)
        axes[-1, c].set_xticks(range(len(GROUPS)), [{"uniform": "uniform start\n(no ΔG)"}.get(x, x) for x in GROUPS])
    if STEM in LEGENDS:
        from matplotlib.patches import Patch
        h = [Patch(color=col, label=lab) for col, lab in LEGENDS[STEM]["hue"]]
        h += [Line2D([], [], ls="", marker=m, color="#52514e", ms=8, label=lab) for m, lab in LEGENDS[STEM]["marker"]]
    else:
        h = [Line2D([], [], ls="", marker=s[3], color=s[2], ms=8, label=s[4]) for s in STAGES.values()]
    h.append(Line2D([], [], color="#52514e", ls="--", lw=0.8, label="target (band: measured ±σ)"))
    h.append(Line2D([], [], color="#52514e", ls=":", lw=1, label="p0 recovery of the variant (recovery row)"))
    fig.legend(handles=h, loc="lower center", ncol=3 if STEM in LEGENDS else 2, frameon=False, fontsize=9)
    fig.suptitle(TITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.savefig(out/f"{STEM}{'' if CAL_SOURCE == 'ens' else '_'+CAL_SOURCE}_effect.png", dpi=150)
    plt.close(fig)


def main():
    global STAGES, STEM, TITLE, CAL_SOURCE, GROUPS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=HERE/"_moprp_soft_20261121")
    ap.add_argument("--layout", choices=tuple(LAYOUTS), default="soft",
                    help="soft: free / fixed / soft arms (14 peptides scored); xa2C: soft-uniform with and without "
                         "60-74 / 68-75 (run selected with --score-exclude xa2C, 12 peptides scored); xa2C_p0: both soft "
                         "pairings and free KL(w||p0), with and without 60-74 / 68-75")
    ap.add_argument("--cal", choices=("ens", "single"), default="ens",
                    help="BV offset of the arms: ens (per ensemble, default) or single (single structure); "
                         "single writes <layout>_single outputs")
    ap.add_argument("--groups", default=",".join(GROUPS),
                    help="comma-separated p0 variants to show, in order, 'uniform' last (default: all)")
    args = ap.parse_args()
    CAL_SOURCE = args.cal
    GROUPS = tuple(args.groups.split(","))
    STAGES, STEM = LAYOUTS[args.layout], args.layout
    TITLE = TITLES[args.layout]
    if args.cal != "ens":
        TITLE += f"\nBV offset from the single structure (cal-{args.cal}-offset)"
    TITLE += " (rule-D picks; large: fold means, small: folds)"
    d = load(args.run)
    d.to_csv(args.run/f"summary_{STEM}{'' if args.cal == 'ens' else '_'+args.cal}.csv", index=False)
    cols = ["ho_chi2", "d_ho_chi2", "flags", "rec", "rec_cum", "ESS", "Folded", "PUF1", "PUF2", "PUF2like", "PUF3u",
            "dG_PUF1type", "dG_PUF2type", "soft_pen", "S", "replay"]
    order = {s: i for i, s in enumerate(STAGES)}
    m = d.groupby(["ensemble", "group", "stage"])[cols].mean().reset_index()
    m = m.sort_values(["ensemble", "group", "stage"], key=lambda s: s.map(order) if s.name == "stage" else s)
    with pd.option_context("display.width", 250):
        print(m.round(3).to_string(index=False))
    figure(d, args.run)


if __name__ == "__main__":
    main()
