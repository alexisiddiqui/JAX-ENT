"""Supplementary residue-profile figures for the aSyn residue-PF reweighting (composite style).

  tris  : average bound Tris per residue (Tris-MD only) -- prior (uniform weights) vs reweighted ensemble.
          Lines = means, bands = +/- 1 SD over frames (reweighted: weighted SD); reweighted curves are averaged
          over the three split picks of the selection rule.
  lnpf  : residue ln PF per condition -- experimental target, uniform prior at the default BV (0.35, 2.0),
          uniform prior at the stage-1 calibrated BV (parameter-fitting only), and the reweighted ensemble at the
          calibrated BV. Reweighted line = mean over the three split picks, band = min..max over them. Residues
          without a target are shaded.

One page per (loss, selection rule) of the run; --what picks the figure.

  python jaxent/examples/4_aSyn/analysis/plot_supp_residue_profiles_aSyn.py --what tris --ensemble tris --out <dir>
  python jaxent/examples/4_aSyn/analysis/plot_supp_residue_profiles_aSyn.py --what lnpf --ensemble shaw --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import jaxent.src.interfaces.topology as pt
from jaxent.examples.common.plotting.composite import (COMPOSITE_RC, LABEL_FONTSIZE, display_name, row_label,
                                                       wrapped_suptitle)
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters
from jaxent.src.models.HDX.forward import BV_ForwardPass

HERE = Path(__file__).resolve().parent
EX = HERE.parent
DATA = EX / "data" / "_aSyn"
FIT = EX / "fitting"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
LOSSES = ("MSE", "SigmaMSE")
RULES = ("ruleD_gci", "ruleD_gci_ens", "val_mse_min", "val_sigma_mse_min")
SPLIT_TAG = "seqclu3_strat_segment_noNtip"
BC0, BH0 = 0.35, 2.0
ENSEMBLES = {  # label, features dir, run dir pattern ({L} = loss)
    "tris": ("Tris-MD", DATA / "tris_MD" / "features", "_resPF_seqclu3_{L}_2000_20261113"),
    "control": ("control-MD", DATA / "control_MD" / "features", "_resPF_seqclu3_control1.0us_{L}_2000_20261114"),
    "shaw": ("Shaw-MD", DATA / "shaw_MD" / "features", "_resPF_seqclu3_shaw_{L}_2000_20261114"),
}
TRIS_NPZ = DATA / "tris_MD" / "features" / "tris_residue_contacts.npz"
RULE_TEXT = {"ruleD_gci": "rule D (GCI)", "ruleD_gci_ens": "rule D (GCI + ensemble term)",
             "val_mse_min": "min held-out MSE", "val_sigma_mse_min": r"min held-out $\sigma$-weighted MSE"}
LOSS_TEXT = {"MSE": "MSE", "SigmaMSE": r"$\sigma$-MSE"}

C_TARGET, C_FIT, C_PARAM, C_PRIOR, C_MISS = "#e8890c", "black", "#1b9e9e", "0.45", "0.88"
AXIS_LABEL, TICK = 13, 11
PANEL_IN, LABEL_IN, LEFT_IN, RIGHT_IN, TOP_IN, BOTTOM_IN, HSPACE_IN = (12.0, 2.1), 0.45, 0.75, 0.2, 1.25, 0.6, 0.3


def picks(run: Path, loss: str, rule: str, cond: str):
    d = run / "_selection" / "_extracted" / rule
    files = sorted(d.glob(f"{cond}_{loss}_{SPLIT_TAG}_split*_selected.npz"))
    if len(files) != 3:
        raise FileNotFoundError(f"expected 3 split picks for {cond} in {d}, found {len(files)}")
    out = []
    for f in files:
        z = np.load(f)
        w = np.asarray(z["frame_weights"][0], np.float64)
        out.append((w / w.sum(), float(z["S"]), float(z["bv_bc"][0]), float(z["bv_bh"][0])))
    return out


def lnpf(H, A, w, bc, bh):
    feats = BV_input_features(heavy_contacts=jnp.asarray(H @ w), acceptor_contacts=jnp.asarray(A @ w), k_ints=None)
    return np.asarray(BV_ForwardPass()(feats, BV_Model_Parameters(bv_bc=jnp.asarray([bc]),
                                                                    bv_bh=jnp.asarray([bh]))).log_Pf).reshape(-1)


def page(n, title):
    W = LABEL_IN + LEFT_IN + PANEL_IN[0] + RIGHT_IN
    H = TOP_IN + n * PANEL_IN[1] + (n - 1) * HSPACE_IN + BOTTOM_IN
    fig = plt.figure(figsize=(W, H))
    axes, y = [], H - TOP_IN
    for r in range(n):
        y -= PANEL_IN[1]
        ax = fig.add_axes([(LABEL_IN + LEFT_IN) / W, y / H, PANEL_IN[0] / W, PANEL_IN[1] / H],
                          sharex=axes[0][0] if axes else None)
        la = fig.add_axes([0, y / H, LABEL_IN / W, PANEL_IN[1] / H]); la.set_axis_off()
        axes.append((ax, la))
        y -= HSPACE_IN
    wrapped_suptitle(fig, title)
    return fig, axes


def style(ax, last, ylabel, xlim):
    ax.set_xlim(*xlim)
    ax.set_xticks(np.arange(10, 141, 10))
    ax.tick_params(labelsize=TICK, labelbottom=last)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL)
    ax.grid(True, alpha=0.2, lw=0.6)
    if last:
        ax.set_xlabel("residue", fontsize=AXIS_LABEL)


def legend(fig, handles):
    W, H = fig.get_size_inches()
    fig.legend(handles=handles, loc="lower right", ncol=len(handles), frameon=False, fontsize=11,
               bbox_to_anchor=(1 - RIGHT_IN / W, 1 - (TOP_IN - 0.05) / H))


def tris_pages(run, label, pdf, png_dir):
    z = np.load(TRIS_NPZ)
    resids = np.asarray(z["resids"], int)
    X = np.asarray(z["tris_bound"], np.float64)          # frames x residues
    mu0, sd0 = X.mean(0), X.std(0)
    for loss in LOSSES:
        r = Path(str(run).format(L=loss))
        for rule in RULES:
            fig, axes = page(len(CONDITIONS), f"{label}: residue-wise bound Tris, reweighted ensembles ({LOSS_TEXT[loss]} "
                                              f"fits, {RULE_TEXT[rule]}; mean of the three split picks). Bands: "
                                              f"$\\pm$1 SD over frames.")
            for i, (cond, (ax, la)) in enumerate(zip(CONDITIONS, axes)):
                pk = picks(r, loss, rule, cond)
                if len(pk[0][0]) != X.shape[0]:
                    raise ValueError(f"{TRIS_NPZ} has {X.shape[0]} frames, weights {len(pk[0][0])}")
                mus = [X.T @ w for w, *_ in pk]
                sds = [np.sqrt(np.maximum(((X - m) ** 2).T @ w, 0)) for (w, *_), m in zip(pk, mus)]
                mu, sd = np.mean(mus, 0), np.mean(sds, 0)
                ax.fill_between(resids, mu0 - sd0, mu0 + sd0, color="0.6", alpha=0.18, lw=0)
                ax.fill_between(resids, mu - sd, mu + sd, color="black", alpha=0.16, lw=0)
                ax.plot(resids, mu0, "--", color=C_PRIOR, lw=1.3)
                ax.plot(resids, mu, "-", color=C_FIT, lw=1.4)
                style(ax, i == len(CONDITIONS) - 1, "average bound Tris", (resids.min() - 1, resids.max() + 1))
                S = ", ".join(f"{s:g}" for _, s, *_ in pk)
                ax.text(0.005, 0.95, f"S = {S}", transform=ax.transAxes, ha="left", va="top", fontsize=10)
                row_label(la, rf"$\mathbf{{{'ABCD'[i]}}}$  {display_name(cond)}")
            legend(fig, [Line2D([], [], ls="--", color=C_PRIOR, lw=1.3, label=f"unweighted {label} prior"),
                         Line2D([], [], color=C_FIT, lw=1.4, label="reweighted ensemble")])
            pdf.savefig(fig); fig.savefig(png_dir / f"tris_bound_{loss}_{rule}.png", dpi=200); plt.close(fig)


def lnpf_pages(run, label, feat_dir, pdf, png_dir):
    feat = BV_input_features.load(str(feat_dir / "features.npz"))
    H = np.asarray(feat.heavy_contacts, np.float64); A = np.asarray(feat.acceptor_contacts, np.float64)
    fres = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(feat_dir / "topology.json")])
    u = np.full(H.shape[1], 1.0 / H.shape[1])
    pred_default = lnpf(H, A, u, BC0, BH0)
    for loss in LOSSES:
        r = Path(str(run).format(L=loss))
        fixed = json.loads((Path(str(r) + "_stage1") / "fixed_bv_params.json").read_text())
        for rule in RULES:
            fig, axes = page(len(CONDITIONS), f"{label}: residue ln PF per condition ({LOSS_TEXT[loss]} fits, "
                                              f"{RULE_TEXT[rule]}). Reweighted: mean of the three split picks, band "
                                              f"min$-$max over them; BV calibrated per condition on uniform weights "
                                              f"(residues 20$-$80).")
            for i, (cond, (ax, la)) in enumerate(zip(CONDITIONS, axes)):
                y = np.asarray(np.load(DATA / f"aSyn_PF_{cond}.npz")["log_Pf"], float)
                tr = np.array([int(t.residues[0]) for t in
                               pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")])
                pk = picks(r, loss, rule, cond)
                fx = next(iter(fixed[cond].values()))
                for k, (_, _, bc, bh) in enumerate(pk):   # picks (split 000..002) must carry this run's stage-1 BV
                    s0 = fx[f"{k:03d}"]
                    if abs(bc - s0["bv_bc"]) > 1e-5 or abs(bh - s0["bv_bh"]) > 1e-5:
                        raise RuntimeError(f"{cond} {rule}: pick BV ({bc}, {bh}) != stage 1 {s0}")
                bc, bh = pk[0][2], pk[0][3]
                curves = np.array([lnpf(H, A, w, bc, bh) for w, *_ in pk])
                pred_param = lnpf(H, A, u, bc, bh)
                for m in sorted(set(range(fres.min(), fres.max() + 1)) - set(tr)):
                    ax.axvspan(m - 0.5, m + 0.5, color=C_MISS, lw=0, zorder=0)
                ax.fill_between(fres, curves.min(0), curves.max(0), color="black", alpha=0.18, lw=0)
                ax.plot(fres, pred_default, "--", color=C_PRIOR, lw=1.2)
                ax.plot(fres, pred_param, "-", color=C_PARAM, lw=1.3)
                ax.plot(fres, curves.mean(0), "-", color=C_FIT, lw=1.4)
                ax.plot(tr, y, "-o", color=C_TARGET, lw=1.0, ms=2.6)
                style(ax, i == len(CONDITIONS) - 1, r"$\ln PF$", (fres.min() - 1, fres.max() + 1))
                S = ", ".join(f"{s:g}" for _, s, *_ in pk)
                ax.text(0.005, 0.95, f"s = {bc / BC0:.3f};  S = {S}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=10, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
                row_label(la, rf"$\mathbf{{{'ABCD'[i]}}}$  {display_name(cond)}")
            legend(fig, [Line2D([], [], color=C_TARGET, marker="o", ms=3, lw=1.0, label="experimental target"),
                         Line2D([], [], ls="--", color=C_PRIOR, lw=1.2, label="unweighted, default BV (0.35, 2.0)"),
                         Line2D([], [], color=C_PARAM, lw=1.3, label="unweighted, calibrated BV"),
                         Line2D([], [], color=C_FIT, lw=1.4, label="reweighted ensemble"),
                         Patch(color=C_MISS, label="no target")])
            pdf.savefig(fig); fig.savefig(png_dir / f"lnpf_{loss}_{rule}.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=("tris", "lnpf"), required=True)
    ap.add_argument("--ensemble", choices=tuple(ENSEMBLES), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.what == "tris" and args.ensemble != "tris":
        ap.error("bound-Tris profiles exist for Tris-MD only")
    label, feat_dir, pattern = ENSEMBLES[args.ensemble]
    png_dir = args.out / f"{args.what}_{args.ensemble}"
    png_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(COMPOSITE_RC)
    with PdfPages(args.out / f"{args.what}_{args.ensemble}.pdf") as pdf:
        if args.what == "tris":
            tris_pages(FIT / pattern, label, pdf, png_dir)
        else:
            lnpf_pages(FIT / pattern, label, feat_dir, pdf, png_dir)
    print(f"wrote {args.out / f'{args.what}_{args.ensemble}.pdf'} and {png_dir}/")


if __name__ == "__main__":
    main()
