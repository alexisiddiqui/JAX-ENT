"""Fig 6 composite: Tris_only buffer, Tris-MD vs control-MD, at 0.25 / 0.5 / 1.08 us (full length), one page per selector.

Composite only: crops the Tris_only (first) panel of the script-generated plot_feature_distributions outputs of the
seqclu3 truncation campaigns (compare_md_truncations_aSyn.CAMPAIGNS):
  A  Tris-MD     free_energy_uncertainty_<rule>.png   SD of F over the 3 splits
  B  control-MD  free_energy_uncertainty_<rule>.png
  C  Tris-MD     free_energy_difference_<rule>.png    F_selected - F_unweighted
  D  control-MD  free_energy_difference_<rule>.png
rows = aggregate MD length.  Colour bars are cropped from the same source PNGs (fixed ranges set there).

  python jaxent/examples/4_aSyn/analysis/composite_fig6_truncations_aSyn.py [--out <dir>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_md_truncations_aSyn import CAMPAIGNS, FIT, HERE, LOSSES, RULES

PANEL = (0.06, 0.0, 0.0, 0.753)   # fractional crop (top, bottom, left, right) of the Tris_only panel
CBAR = (0.17, 0.12, 0.952, 0.0)
COLS = (("Tris-MD", "uncertainty", "Tris-MD: SD of F over splits"),
        ("control-MD", "uncertainty", "control-MD: SD of F over splits"),
        ("Tris-MD", "difference", "Tris-MD: F_sel − F_prior"),
        ("control-MD", "difference", "control-MD: F_sel − F_prior"))


def crop(path, frac):
    im = plt.imread(path)
    h, w = im.shape[:2]
    t, b, l, r = frac
    return im[int(t * h):int((1 - b) * h), int(l * w):int((1 - r) * w)]


def plot_dir(md, length, loss):
    pattern = next(p for m, L, p, _ in CAMPAIGNS if m == md and L == length)
    return FIT / pattern.format(loss=loss) / "_selection" / "_extracted" / "plots_feature_distributions"


def composite(rule, loss, out):
    lengths = sorted({L for _, L, _, _ in CAMPAIGNS})
    fig = plt.figure(figsize=(16, 3.7 * len(lengths) + 0.8))
    gs = fig.add_gridspec(len(lengths), 6, width_ratios=[1, 1, 0.16, 1, 1, 0.16], wspace=0.03, hspace=0.06, top=0.95, bottom=0.01)
    for i, L in enumerate(lengths):
        for j, (md, kind, title) in enumerate(COLS):
            ax = fig.add_subplot(gs[i, j + (j >= 2)])
            ax.set_axis_off()
            ax.imshow(crop(plot_dir(md, L, loss) / f"free_energy_{kind}_{rule}.png", PANEL), interpolation="lanczos")
            if i == 0:
                ax.set_title(f"{'ABCD'[j]}.  {title}", fontsize=11, loc="left")
            if j == 0:
                ax.text(-0.04, 0.5, f"{'full ' if L == max(lengths) else ''}{L:g} µs", transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=12, fontweight="bold")
        for c, kind in ((2, "uncertainty"), (5, "difference")):
            ax = fig.add_subplot(gs[i, c])
            ax.set_axis_off()
            ax.imshow(crop(plot_dir("Tris-MD", L, loss) / f"free_energy_{kind}_{rule}.png", CBAR),
                      interpolation="lanczos")
    fig.suptitle(f"Tris_only buffer: Tris-MD vs control-MD by aggregate MD length (9 replicates); selector {rule}; "
                 f"fit loss {loss}", fontsize=12, y=0.985)
    path = out / f"fig6_truncations_{loss}_{rule}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "_md_truncations_20261114" / "fig6_composites")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for loss in LOSSES:
        for rule in RULES:
            composite(rule, loss, args.out)


if __name__ == "__main__":
    main()
