#!/usr/bin/env python3
"""Start-point figure: stage-1 single-structure BV priors fitted from p0 vs from uniform weights (MoPrP).

x groups = prior form x averaging mode (offset/scale x rate/frame-uptake); within each group three variants:
  recipe: KL(w || p0)/S, start p0                                   (kl_dg_p0_adam0.1_cal-single-*)
  p0 Lagrangian, multipliers fixed: [KL(w || u) - lambda.<O>_w]/S,
      start uniform (same objective as the recipe up to a constant)  (kl_dgL_u_adam0.1_cal-single-*)
  KL(w || uniform)/S, start uniform (no p0 information)             (kl_u_adam0.1_cal-single-*)
Colour = prior form (offset blue, scale orange, as in stages 1-2); marker = variant.  Both ensembles side by side.
Rows:
  1  Held-out fit       mean held-out chi2/cell over the 6 folds (grey dash = the arm's S = 0 candidate)
  2  Held-out outliers  mean Sidak-flagged held-out cells (grey dash = S = 0 candidate)
  3  Recovery           rule-D pick per fold (small dots), mean +/- SD; dashed lines = p0 alone and uniform alone
  4  Effective sample size of the rule-D pick (mean, min-max over folds)
The S = 0 candidate is p0 for the recipe and Lagrangian arms (their objective's optimum) and uniform for KL(w || u).

Inputs: analysis/_moprp_bv_prior_start_20261118/{selection.csv, candidates.csv} (rule D, final pool).
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_bv_prior_start.py [--out <png>]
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
RUN = HERE/"_moprp_bv_prior_start_20261118"
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble"), ("AF2_filtered", "AF2 filtered ensemble"))
MODES = (("rate", "rate"), ("frameuptake", "frame-uptake"))
FORMS = {"offset": dict(color="#2a78d6", label="offset prior (k_int · e^−δ)"),
         "scale": dict(color="#eb6834", label="scale prior (bc, bh × s)")}
VARIANTS = (("kl_dg_p0_adam0.1", "o", "KL(w‖p0), start p0  (recipe)"),
            ("kl_dgL_u_adam0.1", "D", "p0 Lagrangian, λ fixed, start uniform"),
            ("kl_u_adam0.1", "v", "KL(w‖uniform), start uniform  (no p0)"))
GROUPS = [(form, mt, mlab) for form in FORMS for mt, mlab in MODES]
DX = np.array([-0.24, 0.0, 0.24])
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
    ax.set_xticks(range(len(GROUPS)), [f"{form}\n{mlab}" for form, _, mlab in GROUPS], color=TEXT, fontsize=9.5)
    ax.set_xlim(-0.55, len(GROUPS)-0.45)
    ax.axvline(1.5, color=GRID, lw=1.2)


def label(ax, x, y, v, fmt="{:.1f}", dy=6, bold=False):
    ax.annotate(fmt.format(v), (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.5,
                color=TEXT, fontweight="bold" if bold else "normal")


def dash(ax, x, y):
    ax.plot([x-0.08, x+0.08], [y, y], color=MUTED, lw=1.6, zorder=2, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN/"start_summary.png")
    args = ap.parse_args()
    sel, prior = load()
    fig = plt.figure(figsize=(14, 17), facecolor=BG)
    head, *rows = fig.subfigures(5, 1, height_ratios=[0.25, 1, 1, 1.15, 0.9], hspace=0.04)
    questions = [
        "1  Held-out fit: prediction of unseen peptides  (lower is better)",
        "2  Held-out outliers: cells beyond the Šidák threshold  (lower is better)",
        "3  Population recovery of the selected weights  (higher is better)",
        "4  How much reweighting: effective sample size of the selected weights"]
    notes = [
        "Marker = rule-D pick (mean over 6 folds); grey dash = the S = 0 candidate (p0 for the recipe and Lagrangian "
        "arms, uniform for KL(w‖uniform)).",
        "Marker = rule-D pick (mean over 6 folds); grey dash = S = 0 candidate.",
        "Small dots = individual folds; marker and bar = mean ± SD.  Dashed lines: recovery of p0 alone and of uniform "
        "weights alone (no fitting).",
        "Fraction of frames effectively in use (1 = uniform); marker = mean, bar = min–max over the 6 folds."]
    axes = []
    for r, sub in enumerate(rows):
        sub.set_facecolor(BG)
        sub.suptitle(questions[r], x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        sub.text(0.02, 0.905, notes[r], ha="left", fontsize=9, color=MUTED)
        axes.append(sub.subplots(1, 2, sharey=True))
        sub.subplots_adjust(left=0.06, right=0.99, top=0.76 if r == 0 else 0.83, bottom=0.14, wspace=0.06)
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        for r in range(4):
            style(axes[r][j])
        axes[0][j].set_title(ens_label, fontsize=11, color=TEXT, pad=8)
        for g, (form, mt, _) in enumerate(GROUPS):
            c = FORMS[form]["color"]
            for v, (base, marker, _) in enumerate(VARIANTS):
                arm = f"{base}_cal-single-{form}-{mt}"
                s = sel[(sel.ensemble == ens) & (sel.arm == arm)]
                p = prior[(prior.ensemble == ens) & (prior.arm == arm)]
                if s.empty:
                    raise SystemExit(f"no rule-D picks for {ens} {arm}")
                x = g+DX[v]
                for r, col in ((0, "ho_chi2"), (1, "ho_n_flags")):
                    dash(axes[r][j], x, p[col].mean())
                    axes[r][j].plot(x, s[col].mean(), marker, color=c, ms=8, zorder=3)
                    label(axes[r][j], x, s[col].mean(), s[col].mean())
                for r, col in ((2, "rec"), (3, "ESS")):
                    ax = axes[r][j]
                    m, sd = s[col].mean(), s[col].std()
                    if r == 2:
                        rng = np.random.default_rng(100*g+v)
                        ax.plot(x+rng.uniform(-0.04, 0.04, len(s)), s[col], marker, color=c, ms=3.5, alpha=0.4,
                                zorder=2)
                    lo, hi = (m-sd, m+sd) if r == 2 else (s[col].min(), s[col].max())   # ESS: range (bounded by 1)
                    ax.errorbar(x, m, yerr=[[m-lo], [hi-m]], fmt="none", ecolor=c, capsize=3, lw=1.4, zorder=3)
                    ax.plot(x, m, marker, color=c, ms=8, zorder=4)
                    label(ax, x, hi, m, fmt="{:.1f}" if r == 2 else "{:.2f}", dy=4, bold=r == 2)
        p0r, ur = REF_REC[ens]
        for yv, txt in ((p0r, f"p0 alone {p0r}"), (ur, f"uniform alone {ur}")):
            axes[2][j].axhline(yv, color=MUTED, ls="--", lw=1)
            axes[2][j].text(-0.5, yv+0.4, txt, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    axes[0][0].set_ylabel("held-out χ² per cell", color=TEXT)
    axes[1][0].set_ylabel("flagged cells", color=TEXT)
    axes[2][0].set_ylabel("recovery %", color=TEXT)
    axes[3][0].set_ylabel("ESS fraction", color=TEXT)
    handles = [Line2D([], [], marker="s", color=f["color"], ls="", ms=9, label=f["label"]) for f in FORMS.values()]
    handles += [Line2D([], [], marker=m, color=MUTED, ls="", ms=8, label=lab) for _, m, lab in VARIANTS]
    handles += [Line2D([], [], color=MUTED, lw=1.6, label="S = 0 candidate")]
    head.set_facecolor(BG)
    head.text(0.5, 0.8, "MoPrP stage 1 revisited — does the fit depend on starting at p0?  Single-structure BV prior, "
              "RW only", ha="center", fontsize=13.5, color=TEXT, fontweight="bold")
    head.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(args.out, dpi=120, facecolor=BG, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
