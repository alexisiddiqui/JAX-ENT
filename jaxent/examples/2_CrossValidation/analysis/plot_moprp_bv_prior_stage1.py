#!/usr/bin/env python3
"""Stage-1 summary figure: single-structure BV prior, offset vs scale, rate vs frame_uptake (MoPrP).

Four rows, one question each, both ensembles side by side (same y scale per row):
  1  Where does each prior start?   median effective ln PF at p0 weights vs the measured-PF median (4.12)
  2  Held-out fit                     mean held-out chi2/cell over the 6 folds: p0 (hollow) -> rule-D pick (filled)
  3  Held-out outliers                mean Sidak-flagged held-out cells: p0 -> rule-D pick
  4  Population recovery              rule-D pick per fold (small dots), mean +/- SD, p0 alone (dashed)

Inputs: fitting/jaxENT/_moprp_bv_calibration_20261115/calibration.csv (calibrated_at == single) and
analysis/_moprp_bv_prior_20261116/{selection.csv, candidates.csv} (rule D, final pool).
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_bv_prior_stage1.py [--out <png>]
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
STAGE1 = HERE/"_moprp_bv_prior_20261116"
ARM = "kl_dg_p0_adam0.1_cal-single-{form}-{mt}"
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble"), ("AF2_filtered", "AF2 filtered ensemble"))
MODES = (("rate", "rate", "rate averaging"), ("frame_uptake", "frameuptake", "frame-uptake averaging"))
FORMS = {"offset": dict(color="#2a78d6", marker="o", label="offset prior  (ln PF − 3.27)", dx=-0.13),
         "scale": dict(color="#eb6834", marker="s", label="scale prior  (ln PF × 0.558)", dx=0.13)}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TARGET = 4.12


def load():
    cal = pd.read_csv(CALIB)
    cal = cal[cal.calibrated_at == "single"]
    sel = pd.read_csv(STAGE1/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    cand = pd.read_csv(STAGE1/"candidates.csv")
    prior = cand[cand.kind == "prior"]
    return cal, sel, prior


def style(ax):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(MODES)), [m[2] for m in MODES], color=TEXT, fontsize=9.5)
    ax.set_xlim(-0.55, len(MODES)-0.45)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=STAGE1/"stage1_summary.png")
    args = ap.parse_args()
    cal, sel, prior = load()
    fig = plt.figure(figsize=(11, 16.5), facecolor="#fcfcfb")
    head, *rows = fig.subfigures(5, 1, height_ratios=[0.22, 1, 1, 1, 1.15], hspace=0.04)
    questions = [
        "1  Where does each prior start?  Median effective ln PF of the starting ensemble (p0) vs the measured PFs",
        "2  Held-out fit: does fitting improve prediction of unseen peptides?  (lower is better)",
        "3  Held-out outliers: cells beyond the Šidák threshold  (lower is better)",
        "4  Population recovery of the selected weights  (higher is better)"]
    notes = [
        "Below the dashed line the model exchanges too fast (under-protected) at the start of the fit.",
        "Hollow = p0 (start), filled = rule-D pick; mean over 6 folds.",
        "Hollow = p0 (start), filled = rule-D pick; mean over 6 folds.",
        "Small dots = individual folds; large marker and bar = mean ± SD; dashed = p0 alone (no fitting)."]
    axes = []
    for r, sub in enumerate(rows):
        sub.set_facecolor("#fcfcfb")
        sub.suptitle(questions[r], x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        sub.text(0.02, 0.905, notes[r], ha="left", fontsize=9, color=MUTED)
        axes.append(sub.subplots(1, 2, sharey=True))
        sub.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.12, wspace=0.08)
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        for r in range(4):
            style(axes[r][j])
        axes[0][j].set_title(ens_label, fontsize=11, color=TEXT, pad=8)
        p0_rec = prior[prior.ensemble == ens].rec.mean()
        for i, (mode, mt, _) in enumerate(MODES):
            for form, f in FORMS.items():
                x = i+f["dx"]
                arm = ARM.format(form=form, mt=mt)
                # row 1: starting median effective ln PF at p0
                c = cal[(cal.ensemble == ens) & (cal["mode"] == mode) & (cal.approach == form)].iloc[0]
                ax = axes[0][j]
                ax.plot(x, c.median_eff_p0, f["marker"], color=f["color"], ms=9)
                ax.annotate(f"{c.median_eff_p0:.1f}", (x, c.median_eff_p0), xytext=(11, -3), textcoords="offset points",
                            fontsize=8.5, color=TEXT)
                # rows 2-3: p0 -> pick
                s = sel[(sel.ensemble == ens) & (sel.arm == arm)]
                p = prior[(prior.ensemble == ens) & (prior.arm == arm)]
                for r, col in ((1, "ho_chi2"), (2, "ho_n_flags")):
                    ax = axes[r][j]
                    a, b = p[col].mean(), s[col].mean()
                    ax.annotate("", (x, b), (x, a), arrowprops=dict(arrowstyle="-|>", color=f["color"], lw=1.6,
                                                                    shrinkA=5, shrinkB=5, alpha=0.8))
                    ax.plot(x, a, f["marker"], mfc="#fcfcfb", mec=f["color"], mew=1.8, ms=9)
                    ax.plot(x, b, f["marker"], color=f["color"], ms=9)
                    ax.annotate(f"{b:.1f}", (x, b), xytext=(11, -3), textcoords="offset points", fontsize=8.5,
                                color=TEXT)
                # row 4: recovery per fold
                ax = axes[3][j]
                rng = np.random.default_rng(i*10+(form == "scale"))
                ax.plot(x+rng.uniform(-0.04, 0.04, len(s)), s.rec, f["marker"], color=f["color"], ms=4, alpha=0.45)
                m, sd = s.rec.mean(), s.rec.std()
                ax.errorbar(x, m, yerr=sd, fmt=f["marker"], color=f["color"], ms=9, capsize=4, lw=1.6)
                ax.annotate(f"{m:.1f}", (x, m), xytext=(12, -3), textcoords="offset points", fontsize=8.5,
                            color=TEXT, fontweight="bold")
        axes[0][j].axhline(TARGET, color=MUTED, ls="--", lw=1)
        axes[0][j].text(-0.5, TARGET+0.04, f"measured PF median {TARGET}", va="bottom", ha="left", fontsize=8.5,
                        color=MUTED)
        axes[0][j].set_ylim(2.4, 4.45)
        axes[3][j].axhline(p0_rec, color=MUTED, ls="--", lw=1)
        axes[3][j].text(-0.5, p0_rec+0.3, f"p0 alone {p0_rec:.1f}", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    axes[0][0].set_ylabel("median ln PF_eff", color=TEXT)
    axes[1][0].set_ylabel("held-out χ² per cell", color=TEXT)
    axes[2][0].set_ylabel("flagged cells", color=TEXT)
    axes[3][0].set_ylabel("recovery %", color=TEXT)
    handles = [Line2D([], [], marker=f["marker"], color=f["color"], ls="", ms=9, label=f["label"]) for f in FORMS.values()]
    handles += [Line2D([], [], marker="o", mfc="#fcfcfb", mec=MUTED, mew=1.8, ls="", ms=9, label="p0 (start of fit)"),
                Line2D([], [], marker="o", color=MUTED, ls="", ms=9, label="rule-D pick")]
    head.set_facecolor("#fcfcfb")
    head.text(0.5, 0.78, "MoPrP stage 1 — single-structure BV prior: offset vs scale, rate vs frame-uptake averaging",
              ha="center", fontsize=13.5, color=TEXT, fontweight="bold")
    head.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(args.out, dpi=130, facecolor="#fcfcfb", bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
