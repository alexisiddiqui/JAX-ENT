#!/usr/bin/env python3
"""Median-calibrated BV priors for MoPrP: offset vs scale, per averaging mode (inspection only, no fits).

The production recipe shifts BV ln PF by delta = median(median.pfact > 0) - median(ensemble ln PF), with the
ensemble side the ARITHMETIC frame mean of ln PF at uniform weights (artifacts/recovery_gulf_20261103/pop
p1_scaled_models.py / p1c_shift_clamp.py).  That summary matches neither uptake forward model, so this script
recalibrates with jaxent.src.analysis.bv_calibration.calibrate_bv_median, using each mode's own effective ln PF:

  rate          ln PF_eff = -ln sum_i w_i exp(-ln PF_i)
  frame_uptake  ln PF_eff = ln k_int - ln k_eff, k_eff the least-squares single exponential for the frame-averaged
                residue uptake at the 15 experimental timepoints (window [0.1/t_max, 10/t_min])

for both scalar forms (offset: k_int * exp(-delta); scale: bc, bh = s * 0.35, s * 2.0) and both reference weights
(uniform, the dG p0).  Residues: the 49 with median.pfact > 0 (the production delta's set).  BV 0.35 / 2.0,
features _featurise_a101_k109 (unscaled k_int, min^-1).

Also reported, through the pipeline forward (BV_uptake_ForwardPass.average_frames + row-normalised peptide map):
peptide chi2/cell (pooled sigma, all 14 peptides x 15 timepoints) and mean residual (exp - pred) at uniform and p0
weights; median residual target - ln PF_eff per region (1-30, 31-58, 59-101).  Reference rows: 'production'
(the tracked delta) and 'none' (uncalibrated), evaluated under each mode.

  python jaxent/examples/2_CrossValidation/fitting/jaxENT/calibrate_moprp_bv_prior.py [--out <dir>]
Writes <out>/{calibration.csv, calibration.json, profiles.png}.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_moprp_recipe_sidecars as R  # noqa: E402

DEFAULT_OUT = HERE/"_moprp_bv_calibration_20261115"
# the ensembles' topology structure (MoPrP_max_plddt_4334.pdb) featurised as one frame with the production settings:
#   featurise_CrossVal_MSAss_Filtered.py --structure 101 --contact-environment all --plain-names --modes switched
#     --output-dir <SINGLE> --trajectory AF2_MSAss=<pdb> --trajectory AF2_filtered=<pdb>
SINGLE = HERE/"_featurise_a101_k109_single4334"
MODES = ("rate", "frame_uptake")
APPROACHES = ("offset", "scale")
WEIGHTS = ("uniform", "p0")
REGIONS = ((1, 30), (31, 58), (59, 101))


def main():
    import jax.numpy as jnp
    from jaxent.examples.common import loading
    from jaxent.examples.common.optimization import create_data_loaders
    from jaxent.src.analysis.bv_calibration import calibrate_bv_median, effective_log_pf
    from jaxent.src.custom_types.key import m_key
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--single", type=Path, default=SINGLE, help="single-structure feature dir (see SINGLE)")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dexp, wts, segs, labels, _ = R.source_data()
    sig = R.sigma_pep(wts)[:, None]*np.ones((1, dexp.shape[1]))
    delta_prod, logp0s, _ = R.load_recipe_inputs()
    pfact = dict(np.loadtxt(R.DATA/"median.pfact"))
    names = loading.load_sequence_residue_names(str(R.SEQUENCE))
    full = R.peptide_dataset(dexp, segs)
    rows, prof = [], {}
    with contextlib.redirect_stdout(io.StringIO()):
        sfeat, stop = loading.load_features_and_topology(str(args.single), "AF2_MSAss")
    sres = np.array([int(t.residues[0]) for t in stop])
    ys = np.array([pfact.get(int(r), -1.0) for r in sres])
    sh, sa, sk = (np.asarray(x, float) for x in (sfeat.heavy_contacts, sfeat.acceptor_contacts, sfeat.k_ints))
    if sh.shape[1] != 1:
        raise ValueError(f"single-structure features have {sh.shape[1]} frames")
    times0 = np.asarray(R.configured_model().params.timepoints, float).reshape(-1)
    single = {}
    for mode in MODES:
        for approach in APPROACHES:
            c = calibrate_bv_median(sh, sa, ys, ys > 0, None, mode, approach, k_ints=sk, timepoints=times0)
            single[(mode, approach)] = c
            print(f"single structure 4334 [{mode:12s} {approach:6s}] s {c.s:.4f} delta {c.delta:+.4f} "
                  f"(uncalibrated median {c.uncalibrated_median:.3f}, at window bound {c.n_at_bound})")
    # pooled fixed points: the median, over the uniform-weight calibrations of both ensembles, of s and delta --
    # per mode ('pooled_<mode>', two values) and over both modes ('pooled_all', four values)
    unif = {}
    for ens in R.ENSEMBLES:
        with contextlib.redirect_stdout(io.StringIO()):
            features, topology = loading.load_features_and_topology(str(R.FEATURES_SRC), ens)
        y = np.array([pfact.get(int(t.residues[0]), -1.0) for t in topology])
        for mode in MODES:
            for approach in APPROACHES:
                unif[(ens, mode, approach)] = calibrate_bv_median(
                    features.heavy_contacts, features.acceptor_contacts, y, y > 0, None, mode, approach,
                    k_ints=features.k_ints, timepoints=times0)
    pooled = {}
    for approach in APPROACHES:
        for name, modes in [*((f"pooled_{m}", (m,)) for m in MODES), ("pooled_all", MODES)]:
            cs = [unif[(e, m, approach)] for e in R.ENSEMBLES for m in modes]
            pooled[(name, approach)] = (float(np.median([c.s for c in cs])), float(np.median([c.delta for c in cs])))
            print(f"{name:20s} {approach:6s} s {pooled[(name, approach)][0]:.4f} delta {pooled[(name, approach)][1]:+.4f} "
                  f"(median of {len(cs)})")
    for ens in R.ENSEMBLES:
        with contextlib.redirect_stdout(io.StringIO()):
            features, topology = loading.load_features_and_topology(str(R.FEATURES_SRC), ens)
            loader = create_data_loaders(full, full, full, features, topology, normalize_sparse_map_rows=True,
                                         residue_names=names)
        M = np.asarray(loader.train.residue_feature_ouput_mapping.todense(), float)
        res = np.array([int(t.residues[0]) for t in topology])
        y = np.array([pfact.get(int(r), -1.0) for r in res])
        mask = y > 0
        h = np.asarray(features.heavy_contacts, float)
        a = np.asarray(features.acceptor_contacts, float)
        k = np.asarray(features.k_ints, float)
        lp = np.asarray(logp0s[ens], float)
        p0 = np.exp(lp - lp.max()); p0 /= p0.sum()
        wsets = {"uniform": np.full(h.shape[1], 1.0/h.shape[1]), "p0": p0}
        print(f"{ens}: {len(res)} residues, {mask.sum()} with median.pfact > 0, median target {np.median(y[mask]):.3f}")
        for mode in MODES:
            model = R.configured_model(mode)
            fwd = model.forward[m_key("HDX_peptide")]
            times = np.asarray(model.params.timepoints, float).reshape(-1)

            def peptide_scores(bc, bh, kfac, w):
                p = dataclasses.replace(model.params, bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]))
                f = dataclasses.replace(features, k_ints=jnp.asarray(k*kfac))
                U = np.asarray(fwd.average_frames(f, p, jnp.asarray(w)).uptake, float)   # (T, R)
                r = dexp - M@U.T
                return float(np.mean((r/sig)**2)), float(np.mean(r))

            cands = []
            for wname in WEIGHTS:
                for approach in APPROACHES:
                    cal = calibrate_bv_median(h, a, y, mask, wsets[wname], mode, approach, k_ints=k, timepoints=times)
                    cands.append((approach, wname, cal.s, cal.delta, cal))
            for approach in APPROACHES:
                c = single[("rate", approach)]           # one frame: rate is exact (no time window)
                cands.append((approach, "single", c.s, c.delta, c))
            for (name, approach), (ps, pd_) in pooled.items():
                cands.append((approach, name, ps, pd_, None))
            cands.append(("production", "-", 1.0, delta_prod[ens], None))
            cands.append(("none", "-", 1.0, 0.0, None))
            for approach, wname, s, delta, cal in cands:
                bc, bh, kfac = s*R.BC, s*R.BH, float(np.exp(-delta))
                row = dict(ensemble=ens, mode=mode, approach=approach, calibrated_at=wname, s=s, delta=delta,
                           bv_bc=bc, bv_bh=bh, k_int_factor=kfac, target_median=float(np.median(y[mask])))
                for wn, w in wsets.items():
                    e, b = effective_log_pf(s*(R.BC*h+R.BH*a)+delta, w, mode, k, times)
                    row[f"median_eff_{wn}"] = float(np.median(e[mask]))
                    row[f"n_at_bound_{wn}"] = int(b[mask].sum())
                    for lo, hi in REGIONS:
                        m = mask & (res >= lo) & (res <= hi)
                        row[f"medres_{lo}-{hi}_{wn}"] = float(np.median(y[m]-e[m]))
                    row[f"chi2_{wn}"], row[f"meanres_{wn}"] = peptide_scores(bc, bh, kfac, w)
                    prof[(ens, mode, approach, wname, wn)] = e
                rows.append(row)
            np.testing.assert_allclose([r["median_eff_uniform"] for r in rows[-len(cands):] if r["calibrated_at"] == "uniform"],
                                       float(np.median(y[mask])), atol=1e-4)
        prof[(ens, "res")], prof[(ens, "y")], prof[(ens, "mask")] = res, y, mask
    df = pd.DataFrame(rows)
    df.to_csv(out/"calibration.csv", index=False)
    (out/"calibration.json").write_text(json.dumps(dict(
        description="Median-calibrated BV priors (calibrate_bv_median); inspection before fits",
        residues="median.pfact > 0 (49)", bv_default=[R.BC, R.BH], features=str(R.FEATURES_SRC),
        rows=rows), indent=2))
    pd.set_option("display.width", 250)
    cols = ["ensemble", "mode", "approach", "calibrated_at", "s", "delta", "bv_bc", "bv_bh", "median_eff_uniform",
            "median_eff_p0", "n_at_bound_uniform", "chi2_uniform", "chi2_p0", "meanres_uniform", "meanres_p0"]
    print(df[cols].round(3).to_string(index=False))
    rcols = ["ensemble", "mode", "approach", "calibrated_at"] + [f"medres_{lo}-{hi}_p0" for lo, hi in REGIONS]
    print(df[rcols].round(2).to_string(index=False))
    plot(prof, out)


def plot(prof, out):
    fig, axes = plt.subplots(len(R.ENSEMBLES), 4, figsize=(18, 4.2*len(R.ENSEMBLES)), sharex=True, sharey="row",
                             squeeze=False)
    for i, ens in enumerate(R.ENSEMBLES):
        res, y, mask = prof[(ens, "res")], prof[(ens, "y")], prof[(ens, "mask")]
        for j, (mode, approach) in enumerate([(m, a) for m in MODES for a in APPROACHES]):
            ax = axes[i, j]
            ax.plot(res[mask], y[mask], "ko", ms=3.5, label="median.pfact > 0")
            ax.plot(res, prof[(ens, mode, "none", "-", "uniform")], "-", color="0.7", lw=1, label="uncalibrated (uniform)")
            ax.plot(res, prof[(ens, mode, "production", "-", "uniform")], ":", color="0.3", lw=1,
                    label="production delta (uniform)")
            ax.plot(res, prof[(ens, mode, approach, "uniform", "uniform")], "-", color="#1f77b4", lw=1.2,
                    label="calibrated at uniform (uniform weights)")
            ax.plot(res, prof[(ens, mode, approach, "p0", "p0")], "--", color="#ff7f0e", lw=1.2,
                    label="calibrated at p0 (p0 weights)")
            ax.axhline(np.median(y[mask]), color="k", lw=0.5, ls="-.")
            ax.set_title(f"{ens}  {mode}  {approach}", fontsize=10)
            if i == len(R.ENSEMBLES)-1:
                ax.set_xlabel("residue (MoPrP seq)")
        axes[i, 0].set_ylabel("ln PF (effective)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Median-calibrated BV priors: target vs effective ln PF (dash-dot = target median over 49 residues)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(out/"profiles.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
