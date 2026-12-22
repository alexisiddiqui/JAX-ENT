#!/usr/bin/env python3
"""Stage-2b figure: frame-uptake + offset, ensemble-calibrated BV prior; start/regulariser x online BV (MoPrP).

x groups = the three start/regulariser variants:
  KL(w || p0), start p0 (recipe)  |  p0 Lagrangian, lambda fixed, start uniform  |  KL(w || uniform), start uniform
within each group five BV settings: RW only (BV fixed at the calibrated prior), and bc/bh trainable with an L1 or L2
penalty centred on the calibrated bc/bh at weight 0.1 or 1.  Colour = penalty (grey RW, purple L1, teal L2);
marker = weight (circle 0.1, square 1).  Both ensembles side by side.
Rows:
  1  Held-out fit       mean held-out chi2/cell over the 6 folds (grey dash = the arm's S = 0 candidate)
  2  Held-out outliers  mean Sidak-flagged held-out cells (grey dash = S = 0 candidate)
  3  Recovery           rule-D pick per fold (small dots), mean +/- SD; dashed lines = p0 alone and uniform alone
  4  Online BV          picked bc / 0.35 per fold and its range (start = 1); bh / 2.0 stays within 0.98-1.02
  5  ESS of the pick    mean, min-max over folds

Inputs: analysis/_moprp_bv_prior_stage2b_20261118/{selection.csv, candidates.csv} (rule D, final pool).
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_bv_prior_stage2b.py [--out <png>]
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
RUN = HERE/"_moprp_bv_prior_stage2b_20261118"
CAL = "cal-ens-offset-frameuptake"
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble"), ("AF2_filtered", "AF2 filtered ensemble"))
STARTS = (("kl_dg_p0_adam0.1", "KL(w‖p0)\nstart p0 (recipe)"),
          ("kl_dgL_u_adam0.1", "p0 Lagrangian, λ fixed\nstart uniform"),
          ("kl_u_adam0.1", "KL(w‖uniform)\nstart uniform (no p0)"))
GREY, PURPLE, TEAL = "#52514e", "#7b3fbf", "#159a8c"
BVS = (("", GREY, "o", "RW only (BV fixed)"),
       ("_bvL1_0.1", PURPLE, "o", "BV + L1, weight 0.1"), ("_bvL1_1", PURPLE, "s", "BV + L1, weight 1"),
       ("_bvL2_0.1", TEAL, "o", "BV + L2, weight 0.1"), ("_bvL2_1", TEAL, "s", "BV + L2, weight 1"))
DX = np.linspace(-0.32, 0.32, len(BVS))
TEXT, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REF_REC = {"AF2_MSAss": (91.7, 73.3), "AF2_filtered": (96.1, 80.8)}   # p0 alone, uniform alone (recipe_inputs.json)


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
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(STARTS)), [lab for _, lab in STARTS], color=TEXT, fontsize=9.5)
    ax.set_xlim(-0.5, len(STARTS)-0.5)
    for b in (0.5, 1.5):
        ax.axvline(b, color=GRID, lw=1.2)


def label(ax, x, y, v, fmt="{:.1f}", dy=6, bold=False):
    ax.annotate(fmt.format(v), (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7,
                color=TEXT, fontweight="bold" if bold else "normal")


def dash(ax, x, y):
    ax.plot([x-0.06, x+0.06], [y, y], color=MUTED, lw=1.6, zorder=2, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN/"stage2b_summary.png")
    args = ap.parse_args()
    sel, prior = load()
    fig = plt.figure(figsize=(14, 21), facecolor=BG)
    head, *rows = fig.subfigures(6, 1, height_ratios=[0.25, 1, 1, 1.15, 0.9, 0.9], hspace=0.04)
    questions = [
        "1  Held-out fit: prediction of unseen peptides  (lower is better)",
        "2  Held-out outliers: cells beyond the Šidák threshold  (lower is better)",
        "3  Population recovery of the selected weights  (higher is better)",
        "4  Online BV: where the picked contact coefficient bc ends up, relative to the calibrated prior (0.35)",
        "5  How much reweighting: effective sample size of the selected weights"]
    notes = [
        "Marker = rule-D pick (mean over 6 folds); grey dash = the S = 0 candidate (p0 for the recipe and Lagrangian "
        "arms, uniform for KL(w‖uniform)).",
        "Marker = rule-D pick (mean over 6 folds); grey dash = S = 0 candidate.",
        "Small dots = individual folds; marker and bar = mean ± SD.  Dashed lines: recovery of p0 alone and of uniform "
        "weights alone (no fitting).",
        "BV arms only.  Dots = bc / 0.35 of each fold's rule-D pick, line = range; 1 = the calibrated start.  bh moves "
        "less (bh / 2.0 within 0.98–1.02 in every pick).",
        "Fraction of frames effectively in use (1 = uniform); marker = mean, bar = min–max over the 6 folds."]
    axes = []
    for r, sub in enumerate(rows):
        sub.set_facecolor(BG)
        sub.suptitle(questions[r], x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        sub.text(0.02, 0.905, notes[r], ha="left", fontsize=9, color=MUTED)
        axes.append(sub.subplots(1, 2, sharey=True))
        sub.subplots_adjust(left=0.06, right=0.99, top=0.76 if r == 0 else 0.83, bottom=0.17, wspace=0.06)
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        for r in range(5):
            style(axes[r][j])
        axes[0][j].set_title(ens_label, fontsize=11, color=TEXT, pad=8)
        for g, (base, _) in enumerate(STARTS):
            for v, (bv, c, marker, _) in enumerate(BVS):
                arm = f"{base}_{CAL}{bv}"
                s = sel[(sel.ensemble == ens) & (sel.arm == arm)]
                p = prior[(prior.ensemble == ens) & (prior.arm == arm)]
                if s.empty:
                    raise SystemExit(f"no rule-D picks for {ens} {arm}")
                x = g+DX[v]
                for r, col in ((0, "ho_chi2"), (1, "ho_n_flags")):
                    dash(axes[r][j], x, p[col].mean())
                    axes[r][j].plot(x, s[col].mean(), marker, color=c, ms=7.5, zorder=3)
                    label(axes[r][j], x, s[col].mean(), s[col].mean())
                ax = axes[2][j]
                rng = np.random.default_rng(100*g+v)
                ax.plot(x+rng.uniform(-0.025, 0.025, len(s)), s.rec, marker, color=c, ms=3.5, alpha=0.4, zorder=2)
                m, sd = s.rec.mean(), s.rec.std()
                ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=c, capsize=3, lw=1.4, zorder=3)
                ax.plot(x, m, marker, color=c, ms=7.5, zorder=4)
                label(ax, x, m+sd, m, dy=4, bold=True)
                if bv:
                    ax = axes[3][j]
                    r_bc = s.bv_bc/0.35
                    ax.plot(x+rng.uniform(-0.025, 0.025, len(s)), r_bc, marker, color=c, ms=4, alpha=0.55, zorder=2)
                    ax.plot([x, x], [r_bc.min(), r_bc.max()], color=c, lw=1.4, zorder=3)
                    ax.annotate(f"{r_bc.min():.2f}–{r_bc.max():.2f}", (x, r_bc.max()), xytext=(0, 5+9*(v % 2 == 0)),
                                textcoords="offset points", ha="center", fontsize=7, color=TEXT)
                ax = axes[4][j]
                m, lo, hi = s.ESS.mean(), s.ESS.min(), s.ESS.max()
                ax.errorbar(x, m, yerr=[[m-lo], [hi-m]], fmt="none", ecolor=c, capsize=3, lw=1.4, zorder=3)
                ax.plot(x, m, marker, color=c, ms=7.5, zorder=4)
                label(ax, x, hi, m, fmt="{:.2f}", dy=4)
        axes[3][j].axhline(1.0, color=MUTED, ls="--", lw=1)
        p0r, ur = REF_REC[ens]
        for yv, txt in ((p0r, f"p0 alone {p0r}"), (ur, f"uniform alone {ur}")):
            axes[2][j].axhline(yv, color=MUTED, ls="--", lw=1)
            axes[2][j].text(-0.47, yv+0.4, txt, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    axes[0][0].set_ylabel("held-out χ² per cell", color=TEXT)
    axes[1][0].set_ylabel("flagged cells", color=TEXT)
    axes[2][0].set_ylabel("recovery %", color=TEXT)
    axes[3][0].set_ylabel("bc picked / calibrated", color=TEXT)
    axes[4][0].set_ylabel("ESS fraction", color=TEXT)
    handles = [Line2D([], [], marker=m, color=c, ls="", ms=8, label=lab) for _, c, m, lab in BVS]
    handles += [Line2D([], [], color=MUTED, lw=1.6, label="S = 0 candidate")]
    head.set_facecolor(BG)
    head.text(0.5, 0.8, "MoPrP stage 2b — frame-uptake + offset, ensemble-calibrated prior: start point × online BV",
              ha="center", fontsize=13.5, color=TEXT, fontweight="bold")
    head.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(args.out, dpi=120, facecolor=BG, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
