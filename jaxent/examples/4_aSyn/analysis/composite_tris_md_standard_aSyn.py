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

  python jaxent/examples/4_aSyn/analysis/composite_tris_md_standard_aSyn.py --ensemble tris|shaw|{tris,control,shaw}-offset|{tris,control,shaw}-offset71 --out <dir> [--plots-subdir plots_feature_distributions_styled]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling module, also under python -I
from compare_md_truncations_aSyn import (  # noqa: E402
    CONDITIONS, DATA, FIT, LOSSES, RULES, SPLIT, STATE_COLOURS, STATES, TITLE_KEEP, selector_text)
from jaxent.examples.common.plotting.composite import (  # noqa: E402
    COMPOSITE_RC, align_to_frame, column_title, composite_grid, crop_panels, display_name, row_label, show_cbar, show_tile,
    wrap_title, wrapped_suptitle)

# ensemble: (run-dir pattern, coarse-label dir, output stem, title)
ENSEMBLES = {
    "tris": ("_resPF_seqclu3_{loss}_2000_20261113", "_cluster_inertia", "tris_md_standard",
             "Tris-MD (1.08 µs, 9 replicates)"),
    "shaw": ("_resPF_seqclu3_shaw_{loss}_2000_20261114", "_cluster_inertia_shaw", "shaw_md_standard",
             "Shaw-MD (a99SB-disp + C36m + C22*, 3 × 30 µs)"),
    # fixed ln PF offset runs (2026-12-07): BV (0.35, 2.0) + delta, matched median on residues 19-21 + 71-76, SigmaMSE
    "tris-offset": ("_resPF_offset_seqclu3_tris1.0us_{loss}_2000_20261207", "_cluster_inertia",
                    "tris_md_offset_standard", "Tris-MD (1.08 µs, 9 replicates)"),
    "control-offset": ("_resPF_offset_seqclu3_control1.0us_{loss}_2000_20261207", "_cluster_inertia_control",
                       "control_md_offset_standard", "control-MD (1.08 µs, 9 replicates)"),
    "shaw-offset": ("_resPF_offset_seqclu3_shaw_{loss}_2000_20261207", "_cluster_inertia_shaw",
                    "shaw_md_offset_standard", "Shaw-MD (a99SB-disp + C36m + C22*, 3 × 30 µs)"),
    # the same, offset matched on residues 71-76 only (2026-12-08)
    "tris-offset71": ("_resPF_offset71_seqclu3_tris1.0us_{loss}_2000_20261208", "_cluster_inertia",
                      "tris_md_offset71_standard", "Tris-MD (1.08 µs, 9 replicates)"),
    "control-offset71": ("_resPF_offset71_seqclu3_control1.0us_{loss}_2000_20261208", "_cluster_inertia_control",
                         "control_md_offset71_standard", "control-MD (1.08 µs, 9 replicates)"),
    "shaw-offset71": ("_resPF_offset71_seqclu3_shaw_{loss}_2000_20261208", "_cluster_inertia_shaw",
                      "shaw_md_offset71_standard", "Shaw-MD (a99SB-disp + C36m + C22*, 3 × 30 µs)"),
}


def bv_text(ens):
    if ens.endswith("-offset71"):
        return "fixed ln PF offset (matched median, res 71–76)"
    return ("fixed ln PF offset (matched median, res 19–21 + 71–76)" if ens.endswith("-offset")
            else "scaled BV (res 20–80)")


def losses_for(run_pattern):
    """Fit losses with a selection for this run pattern (offset runs: SigmaMSE only)."""
    return [loss for loss in LOSSES if (FIT/run_pattern.format(loss=loss)/"_selection"/"_extracted").exists()]
ROWS = (("landscape", r"$\mathbf{A}$  $\Delta F_{\mathrm{sel}}$"),
        ("difference", r"$\mathbf{B}$  $\Delta F_{\mathrm{sel}} - \Delta F_{\mathrm{prior}}$"),
        ("uncertainty", r"$\mathbf{C}$  $\sigma_{\mathrm{splits}}(\Delta F_{\mathrm{sel}})$"),
        ("difference_vs_Tris_only",
         "$\\mathbf{D}$  $\\Delta F_{\\mathrm{cond}} - \\Delta F_{\\mathrm{ref}}$"))
# centre of the shape triangle (I1/I3 = 0.5) as a fraction of the source axes width (xlim -0.08 .. 1.12)
TRIANGLE_X = (0.5+0.08)/1.2
POP_LABEL = r"$\mathbf{E}$  cluster populations"
FRAME_PX = (400, 380)   # every axes frame of the page is resampled to this size


def coarse_table(run_pattern, cdir):
    """Per (loss, rule, split, condition) coarse-state populations of the selected weights and of the uniform prior."""
    labels = np.load(DATA/cdir/"coarse_cluster_labels.npy", allow_pickle=True)
    M = np.stack([labels == s for s in STATES]).astype(float)
    prior = M.mean(1)
    rows = []
    for loss in losses_for(run_pattern):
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
    title = (f"{ens_title} residue-PF reweighting by buffer — {selector_text(rule, loss)}; "
             f"N-tip 2–9 masked, {bv_text(ens)}, reverse KL, 2000 steps")
    n_title = len(wrap_title(title, 110, TITLE_KEEP))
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
        wrapped_suptitle(fig, title, keep=TITLE_KEEP)
        path = out/f"{stem}_{loss}_{rule}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    global FIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plots-subdir", default="plots_feature_distributions_styled")
    ap.add_argument("--ensemble", choices=sorted(ENSEMBLES), default="tris")
    ap.add_argument("--fit-root", type=Path, default=FIT,
                    help="fitting dir that holds the runs (default: this checkout's fitting/)")
    args = ap.parse_args()
    FIT = args.fit_root
    args.out.mkdir(parents=True, exist_ok=True)
    run_pattern, cdir, stem, _ = ENSEMBLES[args.ensemble]
    coarse = coarse_table(run_pattern, cdir)
    coarse.to_csv(args.out/f"{stem}_coarse_states_per_split.csv", index=False)
    for loss in losses_for(run_pattern):
        for rule in RULES:
            composite(args.ensemble, loss, rule, args.out, coarse, args.plots_subdir)


if __name__ == "__main__":
    main()
