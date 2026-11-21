#!/usr/bin/env python3
"""Stage-2 summary figure: ensemble-calibrated BV prior vs the stage-1 single-structure prior (MoPrP).

x groups = averaging mode x prior form (rate/frame-uptake x offset/scale); within each group four variants:
  single-structure prior, RW only (stage 1)  |  ensemble prior, RW only  |  ensemble prior + online BV, L2 0.1  |  + L2 0.01
Colour = prior form (offset blue, scale orange, as in stage 1); marker = variant.  Both ensembles side by side.
Rows:
  1  Where does each prior start?  median effective ln PF at p0 weights vs the measured-PF median (4.12)
  2  Held-out fit                   mean held-out chi2/cell over the 6 folds (grey dash = p0, the start)
  3  Held-out outliers              mean Sidak-flagged held-out cells (grey dash = p0)
  4  Population recovery            rule-D pick per fold (small dots), mean +/- SD (grey dash = p0 alone)
  5  Online BV                      picked bh / 2.0 and bc / 0.35 (median over folds) vs the calibrated start

Inputs: fitting/jaxENT/_moprp_bv_calibration_20261115/calibration.csv (calibrated_at single / uniform) and
analysis/_moprp_bv_prior_stage2_20261117/{selection.csv, candidates.csv} (rule D, final pool).
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_bv_prior_stage2.py [--out <png>]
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
EXPERIMENT = HERE.parent
CALIB = EXPERIMENT/"fitting"/"jaxENT"/"_moprp_bv_calibration_20261115"/"calibration.csv"
STAGE2 = HERE/"_moprp_bv_prior_stage2_20261117"
RECIPE = "kl_dg_p0_adam0.1"
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble"), ("AF2_filtered", "AF2 filtered ensemble"))
MODES = (("rate", "rate", "rate"), ("frame_uptake", "frameuptake", "frame-uptake"))
FORMS = {"offset": dict(color="#2a78d6", light="#a9c8ee", label="offset prior (k_int · e^−δ)"),
         "scale": dict(color="#eb6834", light="#f5bf9f", label="scale prior (bc, bh × s)")}
# (key, arm template, calibration source, marker, label)
VARIANTS = (("single", "{r}_cal-single-{form}-{mt}", "single", "o", "single-structure prior, RW (stage 1)"),
            ("ens", "{r}_cal-ens-{form}-{mt}", "uniform", "o", "ensemble prior, RW"),
            ("bv0.1", "{r}_cal-ens-{form}-{mt}_bvL2_0.1", "uniform", "D", "ensemble prior, RW + BV (L2 0.1)"),
            ("bv0.01", "{r}_cal-ens-{form}-{mt}_bvL2_0.01", "uniform", "^", "ensemble prior, RW + BV (L2 0.01)"))
GROUPS = [(mode, mt, mlab, form) for mode, mt, mlab in MODES for form in FORMS]
DX = np.array([-0.3, -0.1, 0.1, 0.3])
TEXT, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TARGET = 4.12


def load():
    cal = pd.read_csv(CALIB)
    sel = pd.read_csv(STAGE2/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    cand = pd.read_csv(STAGE2/"candidates.csv")
    return cal, sel, cand[cand.kind == "prior"]


def style(ax):
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(GROUPS)), [f"{form}\n{mlab}" for _, _, mlab, form in GROUPS], color=TEXT, fontsize=9.5)
    ax.set_xlim(-0.55, len(GROUPS)-0.45)
    ax.axvline(1.5, color=GRID, lw=1.2)


def point(ax, x, y, form, marker, filled=True, ms=7.5, light=False):
    f = FORMS[form]
    c = f["light"] if light else f["color"]
    ax.plot(x, y, marker, color=c, mfc=c if filled else BG, mec=c, mew=1.6, ms=ms, zorder=3)


def label(ax, x, y, v, fmt="{:.1f}", dy=6):
    ax.annotate(fmt.format(v), (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7,
                color=TEXT)


def p0dash(ax, x, y):
    ax.plot([x-0.07, x+0.07], [y, y], color=MUTED, lw=1.6, zorder=2, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=STAGE2/"stage2_summary.png")
    args = ap.parse_args()
    cal, sel, prior = load()
    fig = plt.figure(figsize=(15, 21), facecolor=BG)
    head, *rows = fig.subfigures(6, 1, height_ratios=[0.25, 0.85, 1, 1, 1.15, 1], hspace=0.04)
    questions = [
        "1  Where does each prior start?  Median effective ln PF of the starting ensemble (p0) vs the measured PFs",
        "2  Held-out fit: prediction of unseen peptides  (lower is better)",
        "3  Held-out outliers: cells beyond the Šidák threshold  (lower is better)",
        "4  Population recovery of the selected weights  (higher is better)",
        "5  Online BV: where the picked BV parameters end up, relative to production (0.35, 2.0)"]
    notes = [
        "Ensemble priors are calibrated at uniform weights, so they hit 4.12 there; reweighting to p0 moves the "
        "median.  Light = single-structure prior, dark = ensemble prior (shared by the RW and RW+BV arms).",
        "Marker = rule-D pick (mean over 6 folds); grey dash = p0, the start of the fit (no reweighting).",
        "Marker = rule-D pick (mean over 6 folds); grey dash = p0.",
        "Small dots = individual folds; marker and bar = mean ± SD; grey dash = p0 alone (no fitting).",
        "BV arms only.  Filled = bh / 2.0, hollow = bc / 0.35 (median over fold picks); grey dash = calibrated start "
        "(1 for offset priors, s for scale priors)."]
    axes = []
    for r, sub in enumerate(rows):
        sub.set_facecolor(BG)
        sub.suptitle(questions[r], x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        sub.text(0.02, 0.905, notes[r], ha="left", fontsize=9, color=MUTED)
        axes.append(sub.subplots(1, 2, sharey=True))
        sub.subplots_adjust(left=0.06, right=0.99, top=0.76 if r == 0 else 0.83, bottom=0.14, wspace=0.06)
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        for r in range(5):
            style(axes[r][j])
        axes[0][j].set_title(ens_label, fontsize=11, color=TEXT, pad=8)
        for g, (mode, mt, _, form) in enumerate(GROUPS):
            # row 1: start median, single vs ensemble calibration
            for k, (src, light) in enumerate((("single", True), ("uniform", False))):
                c = cal[(cal.ensemble == ens) & (cal["mode"] == mode) & (cal.approach == form)
                        & (cal.calibrated_at == src)].iloc[0]
                x = g+(-0.15 if k == 0 else 0.15)
                point(axes[0][j], x, c.median_eff_p0, form, "o", light=light, ms=9)
                label(axes[0][j], x, c.median_eff_p0, c.median_eff_p0, dy=7)
            for v, (key, tmpl, src, marker, _) in enumerate(VARIANTS):
                arm = tmpl.format(r=RECIPE, form=form, mt=mt)
                s = sel[(sel.ensemble == ens) & (sel.arm == arm)]
                p = prior[(prior.ensemble == ens) & (prior.arm == arm)]
                if s.empty:
                    raise SystemExit(f"no rule-D picks for {ens} {arm}")
                x = g+DX[v]
                light = key == "single"
                for r, col in ((1, "ho_chi2"), (2, "ho_n_flags")):
                    p0dash(axes[r][j], x, p[col].mean())
                    point(axes[r][j], x, s[col].mean(), form, marker, light=light)
                    label(axes[r][j], x, s[col].mean(), s[col].mean())
                ax = axes[3][j]
                p0dash(ax, x, p.rec.mean())
                rng = np.random.default_rng(100*g+v)
                ax.plot(x+rng.uniform(-0.03, 0.03, len(s)), s.rec, marker, color=FORMS[form]["light" if light else
                        "color"], ms=3.5, alpha=0.45, zorder=2)
                m, sd = s.rec.mean(), s.rec.std()
                ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=FORMS[form]["light" if light else "color"], capsize=3,
                            lw=1.4, zorder=3)
                point(ax, x, m, form, marker, light=light)
                ax.annotate(f"{m:.1f}", (x, m+sd), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=7, color=TEXT, fontweight="bold")
                if key.startswith("bv"):
                    ax = axes[4][j]
                    c = cal[(cal.ensemble == ens) & (cal["mode"] == mode) & (cal.approach == form)
                            & (cal.calibrated_at == src)].iloc[0]
                    p0dash(ax, x, c.s)
                    bh, bc = s.bv_bh.median()/2.0, s.bv_bc.median()/0.35
                    point(ax, x, bh, form, marker)
                    point(ax, x, bc, form, marker, filled=False)
                    label(ax, x, max(bh, bc), bh, fmt="{:.2f}")
        axes[0][j].axhline(TARGET, color=MUTED, ls="--", lw=1)
        axes[0][j].text(-0.5, TARGET+0.04, f"measured PF median {TARGET}", va="bottom", ha="left", fontsize=8.5,
                        color=MUTED)
    axes[0][0].set_ylabel("median ln PF_eff at p0", color=TEXT)
    axes[1][0].set_ylabel("held-out χ² per cell", color=TEXT)
    axes[2][0].set_ylabel("flagged cells", color=TEXT)
    axes[3][0].set_ylabel("recovery %", color=TEXT)
    axes[4][0].set_ylabel("picked / production", color=TEXT)
    handles = [Line2D([], [], marker="s", color=f["color"], ls="", ms=9, label=f["label"]) for f in FORMS.values()]
    handles += [Line2D([], [], marker=m, color=MUTED, mfc=("#c9c8c4" if k == "single" else MUTED), mec=MUTED, ls="",
                       ms=8, label=lab) for k, _, _, m, lab in VARIANTS]
    handles += [Line2D([], [], color=MUTED, lw=1.6, label="p0 / calibrated start")]
    head.set_facecolor(BG)
    head.text(0.5, 0.8, "MoPrP stage 2 — ensemble-calibrated BV prior (RW and RW + online BV) vs the stage-1 "
              "single-structure prior", ha="center", fontsize=13.5, color=TEXT, fontweight="bold")
    head.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(args.out, dpi=120, facecolor=BG, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
