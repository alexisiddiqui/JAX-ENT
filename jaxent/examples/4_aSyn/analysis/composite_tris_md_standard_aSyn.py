"""Standard Tris-MD composite: the full 1.08 us Tris-MD residue-PF fit (seqclu3, N-tip masked), one page per loss x
selector, columns = buffer condition  (2026-12-02).

Composite of the script-generated plot_feature_distributions outputs of _resPF_seqclu3_<loss>_2000_20261113 (panels are
cropped at their detected axes frames; colour bars cropped from the same PNGs, fixed ranges set there):
  A  free_energy_landscape_<rule>.png             F of the selected (fold-averaged) ensemble
  B  free_energy_difference_<rule>.png            F_selected - F_prior (uniform)
  C  free_energy_uncertainty_<rule>.png           SD of F over the 3 splits
  D  free_energy_difference_vs_Tris_only_<rule>   F_condition - F_Tris_only (no Tris_only panel)
  E  coarse-state populations (Compact / Rod / Wavy), prior vs pick, mean +- SD over splits, with the per-split picks
     (S, ESS) printed underneath: computed here from the coarse labels and the selected weights as
     compare_md_truncations_aSyn.collect (reproduces its coarse_states_per_split.csv for Tris-MD), and the run's picks.csv.
--ensemble shaw (2026-12-02): the same page for the Shaw-MD fit (_resPF_seqclu3_shaw_<loss>_2000_20261114).

  python jaxent/examples/4_aSyn/analysis/composite_tris_md_standard_aSyn.py --ensemble tris|shaw --out <dir> [--plots-subdir plots_feature_distributions_styled]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_md_truncations_aSyn import CONDITIONS, DATA, FIT, LOSSES, RULES, SPLIT, STATES  # noqa: E402
from jaxent.examples.common.plotting.composite import (  # noqa: E402
    COMPOSITE_RC, align_to_frame, column_title, composite_grid, crop_panels, display_name, row_label, show_cbar, show_tile,
    wrapped_suptitle)

# ensemble: (run-dir pattern, coarse-label dir, output stem, title)
ENSEMBLES = {
    "tris": ("_resPF_seqclu3_{loss}_2000_20261113", "_cluster_inertia", "tris_md_standard",
             "Tris-MD (1.08 µs, 9 replicates)"),
    "shaw": ("_resPF_seqclu3_shaw_{loss}_2000_20261114", "_cluster_inertia_shaw", "shaw_md_standard",
             "Shaw-MD (a99SB-disp + C36m + C22*, 8993 frames)"),
}
ROWS = (("landscape", r"$\mathbf{A}$  $\Delta F_{\mathrm{sel}}$"),
        ("difference", r"$\mathbf{B}$  $\Delta F_{\mathrm{sel}} - \Delta F_{\mathrm{prior}}$"),
        ("uncertainty", r"$\mathbf{C}$  $\sigma_{\mathrm{splits}}(\Delta F_{\mathrm{sel}})$"),
        ("difference_vs_Tris_only",
         "$\\mathbf{D}$  $\\Delta F_{\\mathrm{cond}} - \\Delta F_{\\mathrm{ref}}$"))
# centre of the shape triangle (I1/I3 = 0.5) as a fraction of the source axes width (xlim -0.08 .. 1.12)
TRIANGLE_X = (0.5+0.08)/1.2
POP_LABEL = r"$\mathbf{E}$  cluster populations"
FRAME_PX = (400, 380)   # every axes frame of the page is resampled to this size
STATE_COLOURS = {"Compact": "#1f77b4", "Rod": "#d62728", "Wavy": "#2ca02c"}


def coarse_table(run_pattern, cdir):
    """Per (loss, rule, split, condition) coarse-state populations of the selected weights and of the uniform prior."""
    labels = np.load(DATA/cdir/"coarse_cluster_labels.npy", allow_pickle=True)
    M = np.stack([labels == s for s in STATES]).astype(float)
    prior = M.mean(1)
    rows = []
    for loss in LOSSES:
        ext = FIT/run_pattern.format(loss=loss)/"_selection"/"_extracted"
        for rule in RULES:
            for k in range(3):
                for cond in CONDITIONS:
                    f = ext/rule/f"{cond}_{loss}_{SPLIT}_split{k:03d}_selected.npz"
                    w = np.asarray(np.load(f)["frame_weights"][0], float)
                    if len(w) != len(labels):
                        raise ValueError(f"{f}: {len(w)} weights vs {len(labels)} labels ({cdir})")
                    p = M @ (w/w.sum())
                    rows.append(dict(loss=loss, rule=rule, split=k, condition=cond,
                                     **{f"p_{s}": p[i] for i, s in enumerate(STATES)},
                                     **{f"prior_{s}": prior[i] for i, s in enumerate(STATES)}))
    return pd.DataFrame(rows)


def coarse_panel(ax, coarse, picks, cond, loss, rule, show_legend):
    g = coarse[(coarse.loss == loss) & (coarse.rule == rule) & (coarse.condition == cond)]
    if len(g) != 3:
        raise ValueError(f"{cond} {loss} {rule}: {len(g)} splits in the coarse table")
    x = np.arange(len(STATES))
    for k, (col, hatch, off) in enumerate((("prior", "////", -0.19), ("p", None, 0.19))):
        for i, s in enumerate(STATES):
            v = g[f"{col}_{s}"].to_numpy()
            ax.bar(x[i]+off, v.mean(), 0.36, yerr=v.std(ddof=1), color="white" if hatch else STATE_COLOURS[s],
                   edgecolor=STATE_COLOURS[s] if hatch else "0.2", hatch=hatch, linewidth=0.8,
                   error_kw=dict(lw=0.7, capsize=2), zorder=2)
            ax.scatter(np.full(v.size, x[i]+off), v, s=6, color="0.15", zorder=3)
    ax.set_xticks(x, STATES, fontsize=10)
    ax.set_ylim(0, 0.75)
    ax.tick_params(labelsize=10)
    ax.grid(axis="y", color="0.9", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    p = picks[(picks.rule == rule) & (picks.condition == cond)].sort_values("split")
    # per-split picks, one line each, below the tick labels (axes coordinates)
    ax.text(0.0, -0.17, "\n".join(f"split {int(r.split):03d}: S = {r.S:g}, ESS = {100*r.ESS:.0f} %"
                                  for r in p.itertuples()), transform=ax.transAxes, ha="left", va="top", fontsize=10,
            linespacing=1.3)
    if show_legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor="white", edgecolor="0.3", hatch="////", label="prior (uniform)"),
                           Patch(facecolor="0.55", edgecolor="0.2", label="rule pick")], fontsize=10, frameon=False,
                  loc="upper right")


def composite(ens, loss, rule, out, coarse, plots_subdir):
    run_pattern, _, stem, ens_title = ENSEMBLES[ens]
    run = FIT/run_pattern.format(loss=loss)/"_selection"
    pdir = run/"_extracted"/plots_subdir
    picks = pd.read_csv(run/"picks.csv", dtype={"split": str})
    picks["split"] = picks.split.astype(int)
    nc = len(CONDITIONS)
    crops = [crop_panels(pdir/f"free_energy_{kind}_{rule}.png", frame_px=FRAME_PX) for kind, _ in ROWS]
    geo = crops[0][2]
    title = (f"{ens_title} residue-PF reweighting by buffer — fit loss {loss}, selector {rule}; "
             "seqclu3 splits, N-tip 2–9 masked, scaled BV (res 20–80), reverse KL, 2000 steps")
    import textwrap
    n_title = len(textwrap.wrap(title, 110))
    with plt.rc_context(COMPOSITE_RC):
        fig, grid = composite_grid(len(ROWS)+1, columns=["tile"]*nc+["cbar"], tile_aspect=geo.aspect,
                                   height_ratios=[1]*len(ROWS)+[1.0], title_lines=n_title)
        for ri, (kind, label) in enumerate(ROWS):
            tiles, cbar, _ = crops[ri]
            conds = CONDITIONS[1:] if kind == "difference_vs_Tris_only" else CONDITIONS
            if len(tiles) != len(conds):
                raise ValueError(f"{kind}: {len(tiles)} panels for {len(conds)} conditions")
            row_label(grid.label_ax(ri), label)
            for ci, cond in enumerate(CONDITIONS):
                ax = grid.ax(ri, ci)
                if cond in conds:
                    show_tile(ax, tiles[conds.index(cond)])
                else:
                    ax.set_axis_off()
                    l, r, b, t = geo.frame_fraction
                    ax.text(geo.frame_x(TRIANGLE_X), (b+t)/2, "reference\n(Tris-only)", ha="center", va="center", fontsize=11,
                            color="0.5", transform=ax.transAxes)
                if ri == 0:
                    column_title(ax, display_name(cond), x=geo.frame_x(TRIANGLE_X))
            show_cbar(grid.ax(ri, nc), cbar, geo)
        er = len(ROWS)
        row_label(grid.label_ax(er), POP_LABEL)
        for ci, cond in enumerate(CONDITIONS):
            ax = grid.ax(er, ci)
            align_to_frame(ax, geo, bottom=0.36, top=0.97)
            coarse_panel(ax, coarse, picks, cond, loss, rule, ci == 0)
            if ci > 0:
                ax.tick_params(labelleft=False)
        wrapped_suptitle(fig, title)
        path = out/f"{stem}_{loss}_{rule}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plots-subdir", default="plots_feature_distributions_styled")
    ap.add_argument("--ensemble", choices=sorted(ENSEMBLES), default="tris")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run_pattern, cdir, stem, _ = ENSEMBLES[args.ensemble]
    coarse = coarse_table(run_pattern, cdir)
    coarse.to_csv(args.out/f"{stem}_coarse_states_per_split.csv", index=False)
    for loss in LOSSES:
        for rule in RULES:
            composite(args.ensemble, loss, rule, args.out, coarse, args.plots_subdir)


if __name__ == "__main__":
    main()
