#!/usr/bin/env python3
"""p0-construction figure (MoPrP): study dG p0 vs the hierarchical p0 variants, frame-uptake + offset, RW only.

x groups = reference used by the regulariser:
  study dG p0 (region indicators; MSAss p0 has PUF2 = 0)  |  hierC (cluster-rule features, PUF3 global; label-
  equivalent)  |  hierB (PUF3 at level 2)  |  hierQ70 (native-contact Q_seg < 0.7)  |  none (KL to uniform)
within each group: KL(w || p0), start p0 (circle) and the p0 Lagrangian with lambda fixed, start uniform (diamond);
the 'none' group has KL(w || uniform), start uniform (triangle).  Colour = reference.  Both ensembles side by side.
Rows:
  1  Held-out fit           mean held-out chi2/cell (grey dash = the arm's S = 0 candidate, i.e. its p0)
  2  Held-out outliers      mean Sidak-flagged held-out cells
  3  Recovery, state target (state_ratios.json, two-state dG 2.2 / 3.1)      rule-D picks, mean +/- SD
  4  Recovery, cumulative target (state_ratios_cumulative.json)             rule-D picks, mean +/- SD
  5  ESS of the pick (mean, min-max over folds)
In rows 3-4 the grey dash is the recovery of the S = 0 candidate (p0 alone): the change from it is what the HDX
data add.

Inputs: analysis/_moprp_p0_hierarchy_20261118/{selection.csv, candidates.csv} (rule D, final pool).
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_p0_hierarchy.py [--out <png>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/"_moprp_p0_hierarchy_20261118"
CAL = "cal-ens-offset-frameuptake"
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble"), ("AF2_filtered", "AF2 filtered ensemble"))
# (label, colour, [(arm base, marker, objective label)])
GROUPS = (("study dG p0\n(region rules)", "#52514e", [("kl_dg_p0_adam0.1", "o"), ("kl_dgL_u_adam0.1", "D")]),
          ("hierC\n(rule features,\nPUF3 global)", "#2a78d6", [("kl_hierC_p0_adam0.1", "o"), ("kl_hierCL_u_adam0.1", "D")]),
          ("hierB\n(PUF3 at\nlevel 2)", "#7fa9e3", [("kl_hierB_p0_adam0.1", "o"), ("kl_hierBL_u_adam0.1", "D")]),
          ("hierQ70\n(native contacts\nQ_seg < 0.7)", "#159a8c", [("kl_hierQ70_p0_adam0.1", "o"),
                                                               ("kl_hierQ70L_u_adam0.1", "D")]),
          ("none\n(KL to uniform)", "#eb6834", [("kl_u_adam0.1", "v")]))
OBJ = {"o": "KL(w‖p0), start p0", "D": "p0 Lagrangian, λ fixed, start uniform", "v": "KL(w‖uniform), start uniform"}
TEXT, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load():
    sel = pd.read_csv(RUN/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    cand = pd.read_csv(RUN/"candidates.csv")
    return sel, cand[cand.kind == "prior"]


def style(ax):
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS], color=TEXT, fontsize=8.5)
    ax.set_xlim(-0.5, len(GROUPS)-0.5)
    for b in np.arange(0.5, len(GROUPS)-0.5):
        ax.axvline(b, color=GRID, lw=1.2)


def label(ax, x, y, v, fmt="{:.1f}", dy=6, bold=False):
    ax.annotate(fmt.format(v), (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.5,
                color=TEXT, fontweight="bold" if bold else "normal")


def dash(ax, x, y):
    ax.plot([x-0.09, x+0.09], [y, y], color=MUTED, lw=1.6, zorder=2, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN/"p0_hierarchy_summary.png")
    args = ap.parse_args()
    sel, prior = load()
    fig = plt.figure(figsize=(15, 21), facecolor=BG)
    head, *rows = fig.subfigures(6, 1, height_ratios=[0.22, 1, 1, 1.1, 1.1, 0.85], hspace=0.04)
    questions = [
        "1  Held-out fit: prediction of unseen peptides  (lower is better)",
        "2  Held-out outliers: cells beyond the Šidák threshold  (lower is better)",
        "3  Recovery vs the state target (two-state ΔG 2.2 / 3.1: Folded 97.1 / PUF1 2.4 / PUF2 0.5 %)",
        "4  Recovery vs the cumulative target (segment ΔGs read cumulatively: Folded 97.5 / PUF1 1.95 / PUF2 0.56 %)",
        "5  How much reweighting: effective sample size of the selected weights"]
    notes = [
        "Marker = rule-D pick (mean over 6 folds); grey dash = the arm's S = 0 candidate (its p0; uniform for KL to "
        "uniform).",
        "Marker = rule-D pick (mean over 6 folds); grey dash = S = 0 candidate.",
        "Small dots = folds; marker and bar = mean ± SD; grey dash = recovery of the S = 0 candidate alone (what p0 "
        "gives before any HDX data).",
        "As row 3, scored against the cumulative-convention target.",
        "Fraction of frames effectively in use (1 = uniform); marker = mean, bar = min–max over the 6 folds."]
    axes = []
    for r, sub in enumerate(rows):
        sub.set_facecolor(BG)
        sub.suptitle(questions[r], x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        sub.text(0.02, 0.905, notes[r], ha="left", fontsize=9, color=MUTED)
        axes.append(sub.subplots(1, 2, sharey=True))
        sub.subplots_adjust(left=0.06, right=0.99, top=0.76 if r == 0 else 0.83, bottom=0.2, wspace=0.06)
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        for r in range(5):
            style(axes[r][j])
        axes[0][j].set_title(ens_label, fontsize=11, color=TEXT, pad=8)
        for g, (_, c, arms) in enumerate(GROUPS):
            dxs = [0.0] if len(arms) == 1 else [-0.18, 0.18]
            for (base, marker), dx in zip(arms, dxs):
                arm = f"{base}_{CAL}"
                s = sel[(sel.ensemble == ens) & (sel.arm == arm)]
                p = prior[(prior.ensemble == ens) & (prior.arm == arm)]
                if s.empty:
                    raise SystemExit(f"no rule-D picks for {ens} {arm}")
                x = g+dx
                for r, col in ((0, "ho_chi2"), (1, "ho_n_flags")):
                    dash(axes[r][j], x, p[col].mean())
                    axes[r][j].plot(x, s[col].mean(), marker, color=c, ms=8, zorder=3)
                    label(axes[r][j], x, s[col].mean(), s[col].mean())
                for r, col in ((2, "rec"), (3, "rec_cum")):
                    ax = axes[r][j]
                    dash(ax, x, p[col].mean())
                    rng = np.random.default_rng(100*g+int(round(10*(dx+1))))
                    ax.plot(x+rng.uniform(-0.04, 0.04, len(s)), s[col], marker, color=c, ms=3.5, alpha=0.4, zorder=2)
                    m, sd = s[col].mean(), s[col].std()
                    ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=c, capsize=3, lw=1.4, zorder=3)
                    ax.plot(x, m, marker, color=c, ms=8, zorder=4)
                    label(ax, x, m+sd, m, dy=4, bold=True)
                ax = axes[4][j]
                m, lo, hi = s.ESS.mean(), s.ESS.min(), s.ESS.max()
                ax.errorbar(x, m, yerr=[[m-lo], [hi-m]], fmt="none", ecolor=c, capsize=3, lw=1.4, zorder=3)
                ax.plot(x, m, marker, color=c, ms=8, zorder=4)
                label(ax, x, hi, m, fmt="{:.2f}", dy=4)
    axes[0][0].set_ylabel("held-out χ² per cell", color=TEXT)
    axes[1][0].set_ylabel("flagged cells", color=TEXT)
    axes[2][0].set_ylabel("recovery % (state)", color=TEXT)
    axes[3][0].set_ylabel("recovery % (cumulative)", color=TEXT)
    axes[4][0].set_ylabel("ESS fraction", color=TEXT)
    handles = [Line2D([], [], marker=m, color=MUTED, ls="", ms=8, label=lab) for m, lab in OBJ.items()]
    handles += [Line2D([], [], color=MUTED, lw=1.6, label="S = 0 candidate (p0 alone)")]
    head.set_facecolor(BG)
    head.text(0.5, 0.8, "MoPrP p0 construction — frame-uptake + offset, ensemble-calibrated prior, RW only",
              ha="center", fontsize=13.5, color=TEXT, fontweight="bold")
    head.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(args.out, dpi=120, facecolor=BG, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
