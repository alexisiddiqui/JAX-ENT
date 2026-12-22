"""MoPrP narrative bar charts: change from each experiment's prior (and absolute values), per ensemble (2026-11-30).

Narrative (user, 2026-11-30); bars = rule-D picks (pool 'final', the picks p1 / p2 were built from), 6 blocks folds,
mean +- SD over folds with the folds as dots; change = pick - its own prior on the same fold.
  1  p0 (prior uniform): the partial-Lagrangian dG p0 itself vs uniform, no reweighting ("oracle": built from the
     measured level dGs), pooled delta -3.300.
  2  p1 (prior uniform): soft restraint + KL(w||u) from uniform, pooled delta, all 14 peptides | without the two
     logPF = 0 peptides 60-74 / 68-75 (p1 = fold mean of the latter's picks; theta +2.40 then from PROPKA: no bar).
  3  p2 (prior p1): KL(w||p1) + theta, all 14 peptides, with (p2 = fold mean of these picks) / without soft.
  4  p3 (prior p2): KL(w||p2) + theta, all 14 peptides, with / without soft (user layout 2026-11-30).
Held-out scores of p1 / p2 and later are not out-of-sample (the priors are fold means over the same blocks folds).

  python .../plot_moprp_narrative_bars.py --output-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ENS = {"AF2_MSAss": "AF2 MSAss", "AF2_filtered": "AF2 Filtered"}       # labels as plot_compare_jaxENT_HDXer.py


def ensemble_colors():
    """The project's ensemble colours (common/plotting/selected_models.py: RoyalBlue / Cyan)."""
    from jaxent.examples.common.plotting.selected_models import _DEFAULT_ENSEMBLE_COLORS
    return {e: _DEFAULT_ENSEMBLE_COLORS[e] for e in ENS}
POOL = "_cal-pool-offset-frameuptake"
HIS = "_cal-poolhis-offset-frameuptake"
# (column title, [(x label, selection dir, arm)])
COLUMNS = [
    ("1 · p0: Oracle\nfrom uniform", [("partial\nLagrangian\n(oracle)", "_moprp_pool_xa2C_20261122", None)]),
    ("2 · p1: EX1 fit\nfrom uniform", [("soft\n+ δ\nall\npeptides", "_moprp_pool_xa2C_20261122",
                                "kl_hierCsoft_u_adam0.1"+POOL),
                               ("soft\n+ δ\nwithout\nlogPF=0", "_moprp_pool_xa2C_20261122",
                                "kl_hierCsoft_u_adam0.1"+POOL+"_xa2C")]),
    ("3 · p2: charge fit\nfrom p1", [("soft\n+ δ + θ", "_moprp_p1_20261124", "kl_hierCp1soft_p0_adam0.1"+HIS),
                          ("no soft\n+ δ + θ", "_moprp_nosoft_20261126", "kl_hierCp1_p0_adam0.1"+HIS)]),
    ("4 · p3: unconstrained\nfrom p2", [("soft\n+ δ + θ", "_moprp_p2_rw_20261128", "kl_hierCp2soft_p0_adam0.1"+HIS),
                          ("no soft\n+ δ + θ", "_moprp_p2_rw_20261128", "kl_hierCp2_p0_adam0.1"+HIS)]),
]
METRICS = [("rec", "recovery (%)", 1.0), ("ho_chi2", "held-out χ²/cell", 1.0), ("ESS", "ESS (%)", 100.0),
           ("ho_n_flags", "held-out Šidák flags", 1.0), ("KL_sel", "KL(w ‖ prior)", 1.0),
           ("KL_w_u", "KL(w ‖ uniform)", 1.0)]
# figures: (file stem, title, kind, [(metric, y label)]); KL_sel of a prior is 0, so its "change" is KL(pick || prior)
FIGURES = [
    ("narrative_change_from_prior", "Change from the prior (pick − prior)", "delta",
     [("rec", "Δ recovery (%)"), ("ho_chi2", "Δ held-out χ²/cell"), ("ho_n_flags", "Δ held-out Šidák flags")]),
    ("narrative_absolute", "Absolute values: prior and pick", "abs",
     [("rec", "recovery (%)"), ("ho_chi2", "held-out χ²/cell"), ("ho_n_flags", "held-out Šidák flags")]),
    ("narrative_weights_change", "Weight change from the prior", "delta",
     [("ESS", "Δ ESS (%)"), ("KL_sel", "KL(pick ‖ prior)")]),
    ("narrative_weights_absolute", "Weights: prior and pick", "abs",
     [("ESS", "ESS (%)"), ("KL_w_u", "KL(w ‖ uniform)")]),
]


def fold_table():
    """One row per (column, x, ensemble, fold): prior and pick values of every metric."""
    rows = []
    for ci, (_, items) in enumerate(COLUMNS):
        for xi, (xl, d, arm) in enumerate(items):
            sel = pd.read_csv(HERE/d/"selection.csv")
            if arm is None:                       # p0 vs uniform: both priors, no reweighting
                pri = sel[(sel.pool == "prior") & (sel.arm == "kl_hierCsoft_u_adam0.1"+POOL)]
                pick = sel[(sel.pool == "prior") & (sel.arm == "kl_hierCsoft_p0_adam0.1"+POOL)]
            else:
                pri = sel[(sel.pool == "prior") & (sel.arm == arm)]
                pick = sel[(sel.pool == "final") & (sel.rule == "D") & (sel.arm == arm)]
            for ens in ENS:
                a = pri[pri.ensemble == ens].drop_duplicates("split_idx").set_index("split_idx").sort_index()
                b = pick[pick.ensemble == ens].drop_duplicates("split_idx").set_index("split_idx").sort_index()
                if len(a) != 6 or len(b) != 6 or list(a.index) != list(b.index):
                    raise ValueError(f"{d} {arm} {ens}: {len(a)} prior / {len(b)} pick folds")
                for k in a.index:
                    r = dict(col=ci, x=xi, xlabel=xl.replace("\n", " "), source=d, arm=arm or "p0 vs uniform",
                             ensemble=ens, fold=k, heldout=a.loc[k, "heldout"])
                    for m, _, sc in METRICS:
                        r[f"prior_{m}"] = sc*float(a.loc[k, m])
                        r[f"pick_{m}"] = sc*float(b.loc[k, m])
                        if arm is None and m == "KL_sel":       # p0 vs its prior uniform: KL(p0 || u)
                            r["prior_KL_sel"], r["pick_KL_sel"] = 0.0, float(b.loc[k, "KL_w_u"])
                        r[f"d_{m}"] = r[f"pick_{m}"]-r[f"prior_{m}"]
                    rows.append(r)
    return pd.DataFrame(rows)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.titlesize": 7.5, "axes.labelsize": 8,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "legend.fontsize": 7, "legend.frameon": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})


def figure(t, kind, out, stem, title, metrics):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    style()
    COLORS = ensemble_colors()
    widths = [len(items) for _, items in COLUMNS]
    fig, ax = plt.subplots(len(metrics), len(COLUMNS), figsize=(7.2, 1.1+1.25*len(metrics)), sharey="row",
                           squeeze=False,
                           gridspec_kw=dict(width_ratios=[w+0.6 for w in widths], wspace=0.22, hspace=0.18))
    rng = np.random.default_rng(0)
    ens_list = list(ENS)
    for ri, (m, lab) in enumerate(metrics):
        for ci, (col_title, items) in enumerate(COLUMNS):
            a = ax[ri, ci]
            for xi in range(len(items)):
                for ei, ens in enumerate(ens_list):
                    g = t[(t.col == ci) & (t.x == xi) & (t.ensemble == ens)]
                    if kind == "delta":
                        bars = [(xi+(ei-0.5)*0.38, g[f"d_{m}"], dict(color=COLORS[ens], edgecolor="0.2",
                                                                       linewidth=0.5))]
                        w = 0.34
                    else:
                        off = (ei-0.5)*0.42
                        bars = [(xi+off-0.095, g[f"prior_{m}"], dict(color="white", edgecolor="0.2",
                                                                     hatch="////", linewidth=0.5)),
                                (xi+off+0.095, g[f"pick_{m}"], dict(color=COLORS[ens], edgecolor="0.2",
                                                                    linewidth=0.5))]
                        w = 0.18
                    for pos, v, kw in bars:
                        a.bar(pos, v.mean(), w, yerr=v.std(ddof=1), error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6),
                              zorder=2, **kw)
                        a.scatter(pos+rng.uniform(-w/4, w/4, len(v)), v, s=4, color="0.15", lw=0, zorder=3)
            a.set_xticks(range(len(items)))
            a.set_xticklabels([x for x, _, _ in items] if ri == len(metrics)-1 else [])
            a.set_xlim(-0.6, len(items)-0.4)
            if kind == "delta":
                a.axhline(0, color="0.3", lw=0.6, zorder=1)
            a.tick_params(axis="x", length=0)
            if ri == 0:
                a.set_title(col_title, loc="left", fontweight="bold")
            if ci == 0:
                a.set_ylabel(lab)
            else:
                a.tick_params(axis="y", labelleft=False)
            a.grid(axis="y", color="0.9", lw=0.5, zorder=0)
    handles = [Patch(facecolor=COLORS[e], edgecolor="0.2", linewidth=0.5, label=ENS[e]) for e in ens_list]
    if kind == "abs":
        handles += [Patch(facecolor="white", edgecolor="0.3", hatch="////", label="prior"),
                    Patch(facecolor="0.6", edgecolor="0.2", linewidth=0.5, label="rule-D pick (ensemble colour)")]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.0)
    fig.text(0.01, -0.01, "Bars: mean ± SD over 6 blocks folds (dots = folds); rule D, final states. Column 1 compares "
             "the p0 prior with uniform (no reweighting). From column 3 on the priors are fold means over the same folds,"
             " so held-out scores are not out-of-sample.", fontsize=6, color="0.35", wrap=True, va="top")
    stem = out/stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("."+ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True)
    out = ap.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    t = fold_table()
    t.to_csv(out/"narrative_folds.csv", index=False)
    agg = (t.groupby(["col", "x", "xlabel", "ensemble"], sort=False)
           [[c for c in t.columns if c.startswith(("prior_", "pick_", "d_"))]].agg(["mean", "std"]))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out/"narrative_summary.csv", index=False)
    for stem, title, kind, metrics in FIGURES:
        figure(t, kind, out, stem, title, metrics)
    print(agg[[f"d_{m}_mean" for m, _, _ in METRICS]].round(2).to_string())


if __name__ == "__main__":
    main()
