#!/usr/bin/env python3
"""MoPrP structure maps for the narrative starting points: uniform, uniform + delta, p0, p0 + delta  (2026-12-01).

Aligned to the narrative bar charts (plot_moprp_narrative_bars.py): BV 0.35 / 2.0, frame-uptake averaging, pooled
delta of cal-pool-offset (-3.300, k_int * exp(-delta); "no delta" = raw HDXrate k_int), p0 = the hierC
partial-Lagrangian prior of kl_hierCsoft_p0_adam0.1_cal-pool-offset-frameuptake.  No His theta (it enters at p2).

Top rows: per-peptide held-out chi^2/cell, mean z^2 over the peptide's timepoints with z = (y - D w)/sigma_p, scored on
the blocks folds that hold the peptide out (weights and delta are fixed, so every held-out fold gives the same value);
a residue takes the mean over the peptides covering it (peptide label ranges, seq numbering).  Black: residues exPfact
sets to ln PF = 0 (both rows); grey: no peptide.
Second set (structure_narrative_flags_<ens>): bottom rows = held-out Sidak flags per peptide, cells with |z| > t_n
(n = the fold's held-out cells, alpha 0.05, as rule D), mean over the folds holding the peptide out.
Bottom rows (structure_narrative_<ens>): residue ln PF_eff (frame uptake, the column's weights and delta) minus the exPfact median ln PF.
Black: residues exPfact sets to ln PF = 0; grey: no target.
Sticks: His64 (mouse His186) and the Cys56-Cys91 disulfide.  Rendered with the system PyMOL.

  python .../render_moprp_narrative_structure.py --campaign <abs campaign dir> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_moprp_peptide_push_structure as RS  # noqa: E402  (pml / crop / hexrgb / system_env)
import select_moprp_recipe_sidecars as SEL  # noqa: E402

R = SEL.R
P0_ARM = "kl_hierCsoft_p0_adam0.1_cal-pool-offset-frameuptake"
ENS = {"AF2_MSAss": "AF2 MSAss", "AF2_filtered": "AF2 Filtered"}
CONDITIONS = [("uniform", False, False), ("uniform + δ", False, True), ("p0", True, False), ("p0 + δ", True, True)]
GREY, BLACK = "#d9d8d4", "#000000"
CHI_CMAP = LinearSegmentedColormap.from_list("oranges_trunc", plt.get_cmap("Oranges")(np.linspace(0.12, 1.0, 256)))
PF_CMAP = plt.get_cmap("PRGn")
FLAG_CMAP = LinearSegmentedColormap.from_list("reds_trunc", plt.get_cmap("Reds")(np.linspace(0.12, 1.0, 256)))
VMAX = 6.0


def residue_range(label):
    a, b = (int(x) for x in label.split("-"))
    return range(a, b+1)


def per_residue(pep):
    """Residue value = mean over the peptides covering it."""
    acc = {}
    for lab, v in pep.items():
        for r in residue_range(lab):
            acc.setdefault(r, []).append(v)
    return {r: float(np.mean(v)) for r, v in acc.items()}


def compute(campaign, ens, delta, times):
    """Per-peptide held-out chi2/cell and per-residue ln PF_eff - target for every condition."""
    from jaxent.src.analysis.bv_calibration import effective_log_pf
    from jaxent.src.models.HDX.BV.features import BV_input_features
    sc = SEL.Scorer(campaign, ens)
    f = BV_input_features.load(str(R.FEATURES_SRC/f"features_{ens}.npz"))
    if not (np.allclose(np.asarray(f.heavy_contacts, float), sc.h)
            and np.allclose(np.asarray(f.acceptor_contacts, float), sc.a)):
        raise ValueError("raw features and campaign features differ in contacts")
    k_raw = np.asarray(f.k_ints, float)
    res = [t["residues"][0] for t in json.loads((R.FEATURES_SRC/f"topology_{ens}.json").read_text())["topologies"]]
    target = dict(np.loadtxt(R.DATA/"median.pfact"))
    p0 = np.exp(sc.logp0_for(P0_ARM))
    p0 /= p0.sum()
    held = {}
    for _, _, _, va in sc.folds:
        for i in va:
            held.setdefault(i, 0)
            held[i] += 1
    L0 = R.BC*sc.h+R.BH*sc.a
    out, pep_rows = {}, []
    for name, use_p0, use_delta in CONDITIONS:
        w = p0 if use_p0 else np.full(sc.F, 1/sc.F)
        d = delta if use_delta else 0.0
        k = k_raw*np.exp(-d)
        P = sc.pred_general(w, mode="frame_uptake", k=k)
        z = (sc.y-P)/sc.sig
        pep, flags, fold_flags = {}, {}, []
        for _, _, _, va in sc.folds:     # Sidak flags: |z| > t_n, n = the fold's held-out cells
            tn = SEL.t_n(z[va].size)
            fold_flags.append(int((np.abs(z[va]) > tn).sum()))
            for i in va:
                flags.setdefault(sc.labels[i], []).append(int((np.abs(z[i]) > tn).sum()))
        flags = {lab: float(np.mean(v)) for lab, v in flags.items()}
        for i, lab in enumerate(sc.labels):
            vals = [float(np.mean(z[i]**2)) for _, _, _, va in sc.folds if i in va]
            if not vals:
                raise ValueError(f"{lab} is never held out")
            if np.ptp(vals) > 1e-9:
                raise ValueError(f"{lab}: held-out chi2 differs between folds for fixed weights")
            pep[lab] = vals[0]
            pep_rows.append(dict(ensemble=ens, condition=name, peptide=lab, ho_chi2_cell=vals[0],
                                 n_heldout_folds=held[i], mean_z=float(np.mean(z[i])),
                                 ho_flags_mean=flags[lab], n_cells=int(z[i].size)))
        eff, _ = effective_log_pf(L0+d, w, "frame_uptake", k_raw, times)
        diff = {int(r): float(e-target[r]) for r, e in zip(res, eff) if r in target and target[r] > 0}
        zero = {int(r) for r in res if r in target and target[r] == 0}
        out[name] = dict(chi=pep, chi_res=per_residue(pep), flags=flags, flags_res=per_residue(flags), diff=diff,
                         zero=zero, flags_per_fold=float(np.mean(fold_flags)),
                         ho_chi2_all=float(np.mean([np.mean(z[va]**2) for _, _, _, va in sc.folds])))
    return out, pd.DataFrame(pep_rows)


def render(args, tag, colours, view, turn):
    png = args.output_dir/f"_tile_{tag}_{view}.png"
    script = args.output_dir/f"_tile_{tag}_{view}.pml"
    script.write_text(RS.pml(colours, png, turn))
    subprocess.run([args.pymol_python, "-m", "pymol", "-cq", str(script)], check=True, env=RS.system_env())
    return RS.crop(plt.imread(png))


def figure(args, data, delta, stem, second, cnorm, pnorm, fnorm):
    """Rows: held-out chi2 (front, back), then ln PF difference (second='pf') or Sidak flags (second='flags')."""
    def colour(d, r, kind):
        if r in d["zero"]:
            return RS.hexrgb(BLACK)
        if kind == "chi":
            return list(CHI_CMAP(cnorm(d["chi_res"][r]))[:3]) if r in d["chi_res"] else RS.hexrgb(GREY)
        if kind == "flags":
            return list(FLAG_CMAP(fnorm(d["flags_res"][r]))[:3]) if r in d["flags_res"] else RS.hexrgb(GREY)
        return list(PF_CMAP(pnorm(np.clip(d["diff"][r], -VMAX, VMAX))))[:3] if r in d["diff"] else RS.hexrgb(GREY)
    bars = {"pf": (pnorm, PF_CMAP, "Bottom: model ln PF_eff − exPfact median ln PF.  Green: model too protected; "
                   "purple: too little.  Black: exPfact ln PF = 0; grey: no target.", "both"),
            "flags": (fnorm, FLAG_CMAP, "Bottom: held-out Šidák flags per peptide (cells with |z| > t_n, n = the "
                      "fold's held-out cells; mean over the folds holding it out; residue = mean over covering "
                      "peptides).\nBlack: exPfact ln PF = 0; grey: no peptide.", "neither")}
    for ens, ens_label in ENS.items():
        fig = plt.figure(figsize=(14, 13.4))
        gs = fig.add_gridspec(6, 4, height_ratios=[1, 1, 0.34, 1, 1, 0.26], hspace=0.06, wspace=0.02)
        for ci, (cond, *_) in enumerate(CONDITIONS):
            d = data[ens][cond]
            for ri, kind in enumerate(("chi", second)):
                col = {r: colour(d, r, kind) for r in range(1, 102)}
                for vi, (view, turn) in enumerate((("front", 0), ("back", 180))):
                    tag = f"{ens}_{cond.replace(' + δ', '_delta')}_{kind}"
                    ax = fig.add_subplot(gs[3*ri+vi, ci])
                    ax.imshow(render(args, tag, col, view, turn))
                    ax.set_axis_off()
                    if ri == 0 and vi == 0:
                        ax.set_title(f"{cond}\nheld-out χ² {d['ho_chi2_all']:.2f}"
                                     + (f" · flags {d['flags_per_fold']:.1f}" if second == "flags" else ""),
                                     fontsize=11,
                                     fontweight="bold")
                    if ci == 0:
                        ax.text(-0.02, 0.5, view, transform=ax.transAxes, rotation=90, ha="right", va="center",
                                fontsize=9, color="0.35")
        for ri, (norm, cmap, label, extend) in enumerate((
                (cnorm, CHI_CMAP, "Top: held-out χ²/cell per peptide (titles: fold means of held-out χ²/cell and Šidák flags; blocks folds; residue = mean over covering "
                 "peptides).  Black: exPfact ln PF = 0; grey: no peptide.", "neither"),
                bars[second])):
            cax = fig.add_subplot(gs[3*ri+2, :])
            pos = cax.get_position()
            cax.set_position([pos.x0+0.2*pos.width, pos.y0+0.62*pos.height, 0.6*pos.width, 0.12*pos.height])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                              extend=extend)
            cb.set_label(label, fontsize=9)
            cb.ax.tick_params(labelsize=8)
        fig.legend(handles=[Patch(color=GREY, label="no peptide / no target"),
                            Patch(color=BLACK, label="exPfact ln PF = 0")], loc="upper right", ncol=2,
                   frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.995))
        fig.suptitle(f"{ens_label}: narrative starting points (BV 0.35 / 2.0, frame uptake, pooled δ = {delta:+.3f}, "
                     "no θ).  Sticks: His64; yellow: Cys56–Cys91", x=0.01, ha="left", fontsize=11, y=0.995)
        for ext in ("png", "pdf"):
            fig.savefig(args.output_dir/f"{stem}_{ens}.{ext}", dpi=200 if ext == "png" else None,
                        bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--pymol-python", default="/usr/bin/python3", help="a Python that can import pymol")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if subprocess.run([args.pymol_python, "-c", "import pymol"], env=RS.system_env()).returncode:
        raise SystemExit(f"{args.pymol_python} cannot import pymol (pass --pymol-python)")
    pri = json.loads((args.campaign/"bv_priors.json").read_text())["priors"]["cal-pool-offset"]
    deltas = {e: pri[e]["frame_uptake"]["delta"] for e in ENS}
    if len({round(v, 9) for v in deltas.values()}) != 1:
        raise ValueError(f"pooled delta differs between ensembles: {deltas}")
    delta = deltas["AF2_MSAss"]
    times = np.asarray(R.configured_model().params.timepoints, float).reshape(-1)
    data, tables = {}, []
    for ens in ENS:
        data[ens], t = compute(args.campaign, ens, delta, times)
        tables.append(t)
    pd.concat(tables).to_csv(args.output_dir/"peptide_heldout_chi2.csv", index=False)
    rows = [dict(ensemble=e, condition=c, residue=r, ln_pf_diff=v) for e in ENS for c, *_ in CONDITIONS
            for r, v in sorted(data[e][c]["diff"].items())]
    pd.DataFrame(rows).to_csv(args.output_dir/"residue_lnpf_diff.csv", index=False)
    allchi = [v for e in ENS for c, *_ in CONDITIONS for v in data[e][c]["chi"].values()]
    cnorm = LogNorm(vmin=max(min(allchi), 1e-2), vmax=max(allchi))
    pnorm = TwoSlopeNorm(vmin=-VMAX, vcenter=0, vmax=VMAX)
    max_flags = max(v for e in ENS for c, *_ in CONDITIONS for v in data[e][c]["flags"].values())
    fnorm = Normalize(vmin=0, vmax=max(max_flags, 1))
    for stem, second in (("structure_narrative", "pf"), ("structure_narrative_flags", "flags")):
        figure(args, data, delta, stem, second, cnorm, pnorm, fnorm)
    summ = pd.concat(tables).pivot_table(index="peptide", columns=["ensemble", "condition"], values="ho_chi2_cell",
                                         sort=False)
    print(summ.round(2).to_string())
    print(pd.concat(tables).pivot_table(index="peptide", columns=["ensemble", "condition"], values="ho_flags_mean",
                                        sort=False).round(2).to_string())
    print({e: {c: round(data[e][c]["flags_per_fold"], 2) for c, *_ in CONDITIONS} for e in ENS})
    print({e: {c: round(data[e][c]["ho_chi2_all"], 2) for c, *_ in CONDITIONS} for e in ENS})


if __name__ == "__main__":
    main()
