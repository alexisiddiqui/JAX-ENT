#!/usr/bin/env python3
"""MoPrP structure coloured by the peptide-push diagnostic and by the residue ln PF misfit  (2026-11-20).

Top row: peptide roles from the leave-one-peptide-out refits (diagnose_moprp_peptide_push.py, lopo.csv; mean share of
KL(w||p0) removed when the peptide is dropped, over all ensembles x p0 variants x regimes):
  drives the move (>= 30 %), contributes (0-30 %), holds it back (< 0), plus the global core 83-90 and residues no
  peptide covers.  Overlaps resolve driver > contributor > holder.
Bottom row: ensemble-model ln PF_eff (AF2_MSAss, uniform weights, frame-uptake effective ln PF with the calibrated
offset delta) minus the exPfact median ln PF (median.pfact), including the residues exPfact sets to 0 (no protection:
these are excluded from the median calibration); residues without a target are grey.
Sticks: His64 (mouse His186, protonated at pH 4) and the Cys56-Cys91 disulfide (mouse 178-213).
Structure: data/MoPrP_max_plddt_4334.pdb (resid == moprp.seq position; mouse = seq + 122).  Rendered with PyMOL.

  python jaxent/examples/2_CrossValidation/analysis/render_moprp_peptide_push_structure.py \
      --campaign jaxent/examples/2_CrossValidation/fitting/jaxENT/_moprp_bv_prior_20261116
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fitting"/"jaxENT"))
import run_moprp_recipe_sidecars as R  # noqa: E402

PDB = HERE.parent/"data"/"MoPrP_max_plddt_4334.pdb"
OFF = 122
ROLE_COLOUR = {"drives the move": "#D55E00", "contributes": "#E69F00", "holds it back": "#009E73",
               "global core 83-90": "#CC79A7", "no peptide": "#d9d8d4"}
CMAP = plt.get_cmap("RdBu_r")
VMAX = 6.0


def roles(lopo):
    share = lopo.groupby("peptide")["frac_removed"].mean()
    per_res = {}
    rank = {"drives the move": 0, "contributes": 1, "global core 83-90": 2, "holds it back": 3}
    for pep, s in share.items():
        a, b = (int(x) for x in pep.split("-"))
        role = ("global core 83-90" if pep == "83-90" else "drives the move" if s >= 0.3
                else "contributes" if s > 0 else "holds it back")
        for r in range(a, b+1):
            if r not in per_res or rank[role] < rank[per_res[r]]:
                per_res[r] = role
    return per_res, share


def residual(campaign, ens="AF2_MSAss"):
    from jaxent.src.analysis.bv_calibration import effective_log_pf
    from jaxent.src.models.HDX.BV.features import BV_input_features
    pri = json.loads((campaign/"bv_priors.json").read_text())["priors"]["cal-ens-offset"][ens]["frame_uptake"]
    f = BV_input_features.load(str(R.FEATURES_SRC/f"features_{ens}.npz"))
    res = [t["residues"][0] for t in json.loads((R.FEATURES_SRC/f"topology_{ens}.json").read_text())["topologies"]]
    L = R.BC*np.asarray(f.heavy_contacts, float)+R.BH*np.asarray(f.acceptor_contacts, float)+pri["delta"]
    times = np.asarray(R.configured_model().params.timepoints, float).reshape(-1)
    eff, _ = effective_log_pf(L, None, "frame_uptake", np.asarray(f.k_ints, float), times)
    target = dict(np.loadtxt(R.DATA/"median.pfact"))
    return {int(r): float(e-target[r]) for r, e in zip(res, eff) if target.get(r, -1.0) >= 0}, pri["delta"]


def crop(img, pad=20):
    """Trim the white border of a rendered tile."""
    ink = np.any(img[..., :3] < 0.98, axis=2)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return img[max(rows[0]-pad, 0):rows[-1]+pad, max(cols[0]-pad, 0):cols[-1]+pad]


def hexrgb(h):
    h = h.lstrip("#")
    return [int(h[i:i+2], 16)/255 for i in (0, 2, 4)]


def pml(colours, png, turn):
    lines = [f"load {PDB}, m", "hide everything", "bg_color white", "set ray_opaque_background, 1",
             "set cartoon_transparency, 0", "set ray_trace_mode, 1", "set ray_trace_gain, 0.08",
             "set antialias, 2", "set cartoon_fancy_helices, 1", "set specular, 0.15", "show cartoon, m",
             "color grey80, m"]
    for i, (r, rgb) in enumerate(sorted(colours.items())):
        lines += [f"set_color c{i}, [{rgb[0]:.4f}, {rgb[1]:.4f}, {rgb[2]:.4f}]", f"color c{i}, m and resi {r}"]
    lines += ["show sticks, m and resi 64 and not name N+C+O", "show sticks, m and resi 56+91 and name CA+CB+SG",
              "set stick_radius, 0.3", "color tv_yellow, m and resi 56+91 and name SG",
              "orient m", f"turn y, {turn}", "zoom m, 2", f"png {png}, width=1400, height=1100, dpi=200, ray=1",
              "quit"]
    return "\n".join(lines)


def system_env():
    """Environment for the system PyMOL (run with --pymol-python, not this venv): no venv / PYTHONPATH leakage."""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env.setdefault("PYMOL_DATA", "/usr/share/pymol/data")
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--pymol-python", default="/usr/bin/python3", help="a Python that can import pymol")
    ap.add_argument("--push-dir", type=Path, default=HERE/"_moprp_peptide_push_20261120")
    args = ap.parse_args()
    out = args.push_dir
    if subprocess.run([args.pymol_python, "-c", "import pymol"], env=system_env()).returncode:
        raise SystemExit(f"{args.pymol_python} cannot import pymol (pass --pymol-python)")
    per_res, share = roles(pd.read_csv(out/"lopo.csv"))
    resid, delta = residual(args.campaign)
    n_res = int(max(per_res) if per_res else 101)
    role_rgb = {r: hexrgb(ROLE_COLOUR[per_res.get(r, "no peptide")]) for r in range(1, 102)}
    norm = TwoSlopeNorm(vmin=-VMAX, vcenter=0, vmax=VMAX)
    resid_rgb = {r: (list(CMAP(norm(np.clip(resid[r], -VMAX, VMAX)))[:3]) if r in resid else hexrgb("#d9d8d4"))
                 for r in range(1, 102)}
    tiles = {}
    for name, col in (("roles", role_rgb), ("residual", resid_rgb)):
        for view, turn in (("front", 0), ("back", 180)):
            png = out/f"_structure_{name}_{view}.png"
            script = out/f"_structure_{name}_{view}.pml"
            script.write_text(pml(col, png, turn))
            subprocess.run([args.pymol_python, "-m", "pymol", "-cq", str(script)], check=True, env=system_env())
            tiles[(name, view)] = crop(plt.imread(png))
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 0.2, 1, 0.13], hspace=0.12, wspace=0.02)
    for i, name in enumerate(("roles", "residual")):
        for j, view in enumerate(("front", "back")):
            ax = fig.add_subplot(gs[2*i, j])
            ax.imshow(tiles[(name, view)])
            ax.set_axis_off()
            ax.set_title("front" if view == "front" else "back (rotated 180° about y)", fontsize=10)
    lab = {k: k for k in ROLE_COLOUR}
    lab["drives the move"] = "drives the move (60-74, 68-75 = mouse 182-197)"
    lab["contributes"] = "contributes (27-31 = mouse 149-153)"
    lab["holds it back"] = "holds the move back (dropping it lets the fit move further)"
    leg = fig.add_subplot(gs[1, :])
    leg.set_axis_off()
    leg.legend(handles=[Patch(color=c, label=lab[k]) for k, c in ROLE_COLOUR.items()], loc="center", ncol=3,
               frameon=False, fontsize=9, title="Top: peptide role in the leave-one-peptide-out refits "
               "(mean over ensembles × p0 variants × free/fixed).  Sticks: His64 = mouse His186 (protonated at "
               "pH 4); yellow: Cys56–Cys91 disulfide", title_fontsize=9)
    cax = fig.add_subplot(gs[3, :])
    pos = cax.get_position()
    cax.set_position([pos.x0+0.2*pos.width, pos.y0+0.55*pos.height, 0.6*pos.width, 0.18*pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal", extend="both")
    cb.set_label(f"Bottom: model ln PF_eff − exPfact median ln PF  (AF2_MSAss, uniform weights, δ = {delta:+.2f}).  "
                 "Red: model too protected; grey: no target.\nIncludes the residues exPfact sets to ln PF = 0 "
                 "(13 of 16 in 60-75), which the median calibration (PF > 0 only) left out.", fontsize=9)
    fig.suptitle("Where the reweighting push comes from (top) and where the forward model misfits the residue "
                 "protection factors (bottom)", fontsize=12, y=0.995)
    fig.savefig(out/"structure_peptide_push.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(share.sort_values().round(3).to_string())
    print("residual 60-75:", {r: round(v, 2) for r, v in resid.items() if 60 <= r <= 75})


if __name__ == "__main__":
    main()
