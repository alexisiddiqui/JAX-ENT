"""Fig 6 composite: Tris-only buffer, Tris-MD vs control-MD, at 0.25 / 0.5 / 1.08 us (full length), one page per selector.

Composite only: crops the Tris_only (first) panel of the script-generated plot_feature_distributions outputs of the
seqclu3 truncation campaigns (compare_md_truncations_aSyn.CAMPAIGNS):
  A  Tris-MD     free_energy_uncertainty_<rule>.png   SD of F over the 3 splits
  B  control-MD  free_energy_uncertainty_<rule>.png
  C  Tris-MD     free_energy_difference_<rule>.png    F_selected - F_unweighted
  D  control-MD  free_energy_difference_<rule>.png
rows = aggregate MD length.  Colour bars are cropped from the same source PNGs (fixed ranges set there).
Layout/style: jaxent/examples/common/plotting/composite.py (frame-detected crops, identical axes size).

  python jaxent/examples/4_aSyn/analysis/composite_fig6_truncations_aSyn.py [--out <dir>] [--plots-subdir plots_feature_distributions_styled]
         [--fit-root <dir holding the runs>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling module, also under python -I
from compare_md_truncations_aSyn import (
    CAMPAIGN_NOTE, CAMPAIGN_OUT, CAMPAIGN_SETS, FIT, HERE, RULES, TITLE_KEEP, selector_text)

from jaxent.examples.common.plotting.composite import (  # noqa: E402
    COMPOSITE_RC, column_title, composite_grid, crop_panels, display_name, row_label, show_cbar, show_tile,
    wrap_title, wrapped_suptitle)

FRAME_PX = (400, 380)   # every axes frame of the page is resampled to this size
# centre of the shape triangle (I1/I3 = 0.5) as a fraction of the source axes width (xlim -0.08 .. 1.12)
TRIANGLE_X = (0.5+0.08)/1.2
COLS = (("Tris-MD", "uncertainty", r"$\mathbf{A}$  Tris-MD: $\sigma_{\mathrm{splits}}(\Delta F_{\mathrm{sel}})$"),
        ("control-MD", "uncertainty", r"$\mathbf{B}$  control-MD: $\sigma_{\mathrm{splits}}(\Delta F_{\mathrm{sel}})$"),
        ("Tris-MD", "difference", r"$\mathbf{C}$  Tris-MD: $\Delta F_{\mathrm{sel}} - \Delta F_{\mathrm{prior}}$"),
        ("control-MD", "difference", r"$\mathbf{D}$  control-MD: $\Delta F_{\mathrm{sel}} - \Delta F_{\mathrm{prior}}$"))


CAMPAIGNS, LOSSES = CAMPAIGN_SETS["scale"]   # set from --bv-approach in main


def plot_dir(md, length, loss, subdir):
    pattern = next(p for m, L, p, _ in CAMPAIGNS if m == md and L == length)
    return FIT / pattern.format(loss=loss) / "_selection" / "_extracted" / subdir


def composite(rule, loss, out, subdir):
    lengths = sorted({L for _, L, _, _ in CAMPAIGNS})
    title = (f"{display_name('Tris_only')} buffer: Tris-MD vs control-MD by aggregate MD length (9 replicates); "
             f"{selector_text(rule, loss)}"
             + next(CAMPAIGN_NOTE[k] for k, (c, _) in CAMPAIGN_SETS.items() if c is CAMPAIGNS))
    with plt.rc_context(COMPOSITE_RC):
        crops = {}
        for L in lengths:
            for md, kind, _ in COLS:
                # first panel = Tris_only; tiles_wanted=1
                crops[md, kind, L] = crop_panels(plot_dir(md, L, loss, subdir) / f"free_energy_{kind}_{rule}.png",
                                                 frame_px=FRAME_PX, tiles_wanted=1)
        geo = next(iter(crops.values()))[2]
        fig, grid = composite_grid(len(lengths), columns=["tile", "tile", "cbar", "tile", "tile", "cbar"],
                                   tile_aspect=geo.aspect, title_lines=len(wrap_title(title, 110, TITLE_KEEP)))
        for i, L in enumerate(lengths):
            row_label(grid.label_ax(i), f"{'full ' if L == max(lengths) else ''}{L:g} µs")
            for j, (md, kind, ctitle) in enumerate(COLS):
                ax = grid.ax(i, j + (j >= 2))
                show_tile(ax, crops[md, kind, L][0][0])
                if i == 0:
                    column_title(ax, ctitle, x=geo.frame_x(TRIANGLE_X))
            for c, kind in ((2, "uncertainty"), (5, "difference")):
                show_cbar(grid.ax(i, c), crops["Tris-MD", kind, L][1], geo)
        wrapped_suptitle(fig, title, keep=TITLE_KEEP)
        path = out / f"fig6_truncations_{loss}_{rule}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    global CAMPAIGNS, LOSSES, FIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--plots-subdir", default="plots_feature_distributions_styled")
    ap.add_argument("--bv-approach", choices=sorted(CAMPAIGN_SETS), default="scale",
                    help="scale: 2026-11-14 scaled-BV runs; offset: 2026-12-07 fixed ln PF offset runs (anchor 19-21 + 71-76); "
                         "offset71: 2026-12-08 runs (anchor 71-76)")
    ap.add_argument("--fit-root", type=Path, default=FIT,
                    help="fitting dir that holds the runs (default: this checkout's fitting/)")
    args = ap.parse_args()
    FIT = args.fit_root
    CAMPAIGNS, LOSSES = CAMPAIGN_SETS[args.bv_approach]
    args.out = args.out or HERE / CAMPAIGN_OUT[args.bv_approach] / "fig6_composites_styled"
    args.out.mkdir(parents=True, exist_ok=True)
    for loss in LOSSES:
        for rule in RULES:
            composite(rule, loss, args.out, args.plots_subdir)


if __name__ == "__main__":
    main()
