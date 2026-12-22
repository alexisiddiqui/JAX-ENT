#!/usr/bin/env python3
"""What the HDX fit does to each p0 (MoPrP): before (p0 alone) -> after (rule-D pick), frame-uptake + offset.

Forward model for every arm here: BV bc 0.35, bh 2.0 (fixed), frame-uptake averaging, k_int * exp(-delta) with delta
calibrated on the ENSEMBLE at uniform weights (median ln PF over the 49 residues with median.pfact > 0):
delta -3.1255 (AF2 MSAss), -3.1705 (AF2 filtered).  Reweighting only (no BV training).

x = the reference p0 used by the regulariser KL(w || p0)/S (start at p0); 'uniform' = KL(w || uniform).
Each x has an open marker (the S = 0 candidate, i.e. p0 alone, before any HDX data) and an arrow to the filled
marker (rule-D pick, mean over the 6 block folds; bar = min-max over folds).
Rows:
  1  CHANGE in held-out chi2 per cell from p0 alone to the pick, paired per fold (small dots = folds); the absolute
     value is in the labels (before -> after, mean over folds; the folds hold out different peptides, so the absolute
     range over folds, ~6-9.5, mostly reflects which peptides are held out)
  2  recovery vs the state target (state_ratios.json), (1 - sqrt JSD) * 100
  3-6  cluster populations (%) Folded / PUF1 / PUF2 / PUF3 + unfolded, dashed line = target
The p0-Lagrangian arms started at uniform give near-identical picks to KL(w || p0) started at p0 (the printed check:
max per-fold difference <= 1.7 recovery / population points, fold means agree), so only the latter are drawn.
With --fixed-run, each hierarchical p0 also shows the fixed-shell arm kl_<v>fix_p0_adam0.1 (square): the same fit
with the p0 level constraints held exactly (shell masses fixed at p0; only weights within a shell are fitted).

Inputs: analysis/_moprp_p0_hierarchy_20261118/{selection.csv, candidates.csv}, analysis/state_ratios.json
[, <fixed-run>/selection.csv].
  python jaxent/examples/2_CrossValidation/analysis/plot_moprp_p0_effect.py [--fixed-run <dir>] [--out <png>]
"""
from __future__ import annotations

import argparse
import json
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
ENSEMBLES = (("AF2_MSAss", "AF2 MSAss ensemble  (δ = −3.13)"), ("AF2_filtered", "AF2 filtered ensemble  (δ = −3.17)"))
# (label, colour, KL(w||p0) start-p0 arm, Lagrangian start-uniform twin or None, fixed-shell arm or None)
GROUPS = (("study p0\n(region rules)", "#52514e", "kl_dg_p0_adam0.1", "kl_dgL_u_adam0.1", None),
          ("hierC\n(cluster rules,\nPUF3 global)", "#2a78d6", "kl_hierC_p0_adam0.1", "kl_hierCL_u_adam0.1",
           "kl_hierCfix_p0_adam0.1"),
          ("hierB\n(PUF3 at\nlevel 2)", "#7fa9e3", "kl_hierB_p0_adam0.1", "kl_hierBL_u_adam0.1", "kl_hierBfix_p0_adam0.1"),
          ("hierQ70\n(native contacts\nQ_seg < 0.7)", "#159a8c", "kl_hierQ70_p0_adam0.1", "kl_hierQ70L_u_adam0.1",
           "kl_hierQ70fix_p0_adam0.1"),
          ("uniform\n(no p0)", "#eb6834", "kl_u_adam0.1", None, None))
TEXT, MUTED, GRID, BG, TARGET = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#c0392b"
DX = 0.17


def targets():
    pops = json.loads((HERE/"state_ratios.json").read_text())["fractional_populations"]
    f = lambda k: 100*pops.get(k, {}).get("fraction", 0.0)
    return dict(Folded=f("folded"), PUF1=f("PUF1"), PUF2=f("PUF2"), PUF3u=f("PUF3")+f("unfolded"))


def load(fixed_run=None):
    sel = pd.read_csv(RUN/"selection.csv")
    if fixed_run is not None:
        sel = pd.concat([sel, pd.read_csv(fixed_run/"selection.csv")], ignore_index=True)
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")].copy()
    cand = pd.read_csv(RUN/"candidates.csv")
    prior = cand[cand.kind == "prior"].copy()
    for df in (sel, prior):
        for s in ("Folded", "PUF1", "PUF2"):
            df[s] = 100*df[f"pop_{s}"]
        df["PUF3u"] = 100*(df.pop_PUF3+df.pop_unfolded)
    return sel, prior


def check_twins(sel):
    for ens, _ in ENSEMBLES:
        for _, _, a, b, _ in GROUPS:
            if b is None:
                continue
            A = sel[(sel.ensemble == ens) & (sel.arm == f"{a}_{CAL}")].set_index("split_idx")
            B = sel[(sel.ensemble == ens) & (sel.arm == f"{b}_{CAL}")].set_index("split_idx")
            d = (A[["rec", "Folded", "PUF1", "PUF2"]]-B[["rec", "Folded", "PUF1", "PUF2"]]).abs().to_numpy().max()
            print(f"{ens:12s} {a} vs {b}: max |diff| rec/pop over folds = {d:.3f}")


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


def before_after(ax, xb, c, before, afters, fmt):
    """Open marker at (xb, before); for each (x, value, lo, hi, marker) in afters an arrow to a filled marker."""
    ax.plot(xb, before, "o", mfc=BG, mec=c, mew=1.8, ms=8, zorder=3)
    ax.annotate(fmt.format(before), (xb, before), xytext=(-5, 0), textcoords="offset points", ha="right",
                va="center", fontsize=7.5, color=MUTED)
    for x, after, lo, hi, marker in afters:
        ax.annotate("", xy=(x, after), xytext=(xb, before),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=5, shrinkB=5, mutation_scale=10),
                    zorder=2)
        ax.errorbar(x, after, yerr=[[after-lo], [hi-after]], fmt="none", ecolor=c, capsize=3, lw=1.2, zorder=3)
        ax.plot(x, after, marker, color=c, ms=8 if marker == "o" else 7.5, zorder=4)
        ax.annotate(fmt.format(after), (x, after), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=7.5, color=TEXT, fontweight="bold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixed-run", type=Path, help="selection dir holding the fixed-shell arms")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.out is None:
        args.out = (args.fixed_run/"p0_effect_fixed_shells.png") if args.fixed_run else RUN/"p0_effect_before_after.png"
    sel, prior = load(args.fixed_run)
    check_twins(sel)
    tgt = targets()
    T = lambda k: f"{tgt[k]:.2f}" if k != "Folded" else f"{tgt[k]:.1f}"
    rows = [("ho_chi2", "Δ held-out χ² per cell\n(after − before)", "{:.2f}", None,
             "1  Prediction of unseen peptides: fitting barely changes it (≈ 7.5–7.8 per cell for every p0; "
             "labels = before → after)"),
            ("rec", "recovery %", "{:.1f}", None,
             "2  Recovery of the target populations  (100 = exact): free fits lower it from every p0"
             + ("; fixed shells hold it for hierC MSAss, raise it for hierB MSAss, lower it elsewhere" if args.fixed_run else "")),
            ("Folded", "Folded %", "{:.1f}", tgt["Folded"], f"3  Folded population  (target {T('Folded')} %, dashed)"),
            ("PUF1", "PUF1 %", "{:.2f}", tgt["PUF1"],
             f"4  PUF1 population  (target {T('PUF1')} %): free fits push it UP from every p0, even far above the target"
             + ("; fixed shells pin it for hierC/B, hierQ70 still rises inside its shells" if args.fixed_run else "")),
            ("PUF2", "PUF2 %", "{:.2f}", tgt["PUF2"], f"5  PUF2 population  (target {T('PUF2')} %)"),
            ("PUF3u", "PUF3 + unfolded %", "{:.2f}", tgt["PUF3u"],
             f"6  PUF3 + unfolded population  (target {T('PUF3u')} %)")]
    fig = plt.figure(figsize=(15, 4.1*len(rows)+1.2), facecolor=BG)
    head, *subs = fig.subfigures(len(rows)+1, 1, height_ratios=[0.3]+[1]*len(rows), hspace=0.02)
    axes = []
    for (col, ylab, fmt, t, q), sub in zip(rows, subs):
        sub.set_facecolor(BG)
        sub.suptitle(q, x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
        ax2 = sub.subplots(1, 2, sharey=True)
        sub.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.2, wspace=0.06)
        axes.append(ax2)
        for j, (ens, ens_label) in enumerate(ENSEMBLES):
            ax = ax2[j]
            style(ax)
            if col == "ho_chi2":
                ax.set_title(ens_label, fontsize=11, color=TEXT, pad=8)
            if t is not None:
                ax.axhline(t, color=TARGET, ls="--", lw=1.3, zorder=1)
            if col == "PUF3u" and ens == "AF2_filtered":
                ax.text(0.5, 0.5, "no PUF3 / unfolded frames in this ensemble", transform=ax.transAxes, ha="center",
                        va="center", fontsize=10, color=MUTED)
                continue
            for g, (_, c, arm, _, fix) in enumerate(GROUPS):
                p = prior[(prior.ensemble == ens) & (prior.arm == f"{arm}_{CAL}")]
                picks = [(arm, "o")] + ([(fix, "s")] if fix and args.fixed_run else [])
                xs = [g+DX] if len(picks) == 1 else [g-0.02, g+0.28]
                xb = g-DX if len(picks) == 1 else g-0.3
                found = []
                for (a, marker), x in zip(picks, xs):
                    s = sel[(sel.ensemble == ens) & (sel.arm == f"{a}_{CAL}")]
                    if s.empty or p.empty:
                        raise SystemExit(f"missing rows for {ens} {a}")
                    found.append((s, marker, x))
                if col == "ho_chi2":
                    ax.axhline(0, color=MUTED, lw=1.0, zorder=1)
                    for k, (s, marker, x) in enumerate(found):
                        d = s.set_index("split_idx")[col]-p.set_index("split_idx")[col]
                        xd = x-0.08 if len(found) > 1 else g
                        rng = np.random.default_rng(10*g+j+100*k)
                        ax.plot(xd+rng.uniform(-0.04, 0.04, len(d)), d, marker, color=c, ms=4, alpha=0.45, zorder=2)
                        ax.plot(xd, d.mean(), "D" if marker == "o" else "s", color=c, ms=8 if marker == "o" else 7.5,
                                zorder=3)
                        ax.annotate(f"{p[col].mean():.2f}→{s[col].mean():.2f}", (xd, d.mean()), xytext=(7, 0),
                                    textcoords="offset points", ha="left", va="center", fontsize=7.5, color=TEXT)
                    continue
                before_after(ax, xb, c, p[col].mean(),
                             [(x, s[col].mean(), s[col].min(), s[col].max(), m) for s, m, x in found], fmt)
            if j == 0:
                ax.set_ylabel(ylab, color=TEXT)
        lo, hi = ax2[0].get_ylim()
        ax2[0].set_ylim(lo-0.04*(hi-lo), hi+0.08*(hi-lo))
    handles = [Line2D([], [], marker="o", mfc=BG, mec=MUTED, mew=1.8, ls="", ms=8, label="before: p0 alone (S = 0)"),
               Line2D([], [], marker="o", color=MUTED, ls="", ms=8, label="after: rule-D pick (mean, bar = fold range)"),
               Line2D([], [], marker="D", color=MUTED, ls="", ms=7, label="row 1: mean paired change (dots = folds)"),
               *([Line2D([], [], marker="s", color=MUTED, ls="", ms=7,
                         label="fixed shells: p0 level masses held exactly")] if args.fixed_run else []),
               Line2D([], [], color=TARGET, ls="--", lw=1.3, label="target (two-state ΔG 2.2 / 3.1 kcal/mol)")]
    head.set_facecolor(BG)
    head.text(0.5, 0.86, "MoPrP — what fitting the peptide HDX data does to each p0", ha="center", fontsize=14,
              color=TEXT, fontweight="bold")
    head.text(0.5, 0.56, "BV bc 0.35 / bh 2.0 fixed, frame-uptake averaging, k_int · e^(−δ) with δ calibrated on the "
              "ensemble (uniform weights); reweighting only, 6 block folds", ha="center", fontsize=10, color=MUTED)
    head.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(args.out, dpi=110, facecolor=BG, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
