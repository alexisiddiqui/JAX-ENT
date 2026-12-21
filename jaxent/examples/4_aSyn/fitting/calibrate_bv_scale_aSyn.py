"""Stage 1 of the residue-PF campaign: one BV scale s per condition, fitted on residues 20-80 with uniform
frame weights, then (bc, bh) = s * (0.35, 2.0) are pinned for the reweighting sweep.

Prediction: jaxent BV_ForwardPass (log_pf averaging, i.e. the residue-PF path used by
optimise_aSyn_conditions_BV.py) on the uniform-weight mean contacts of the ensemble.  Because ln PF is linear
in (bc, bh), scaling both by s scales the prediction: s = max(0, p.y / p.p) is the exact least-squares
optimum of the pipeline's hdx_pf_l2_loss restricted to residues 20-80 (verified numerically below with the
jaxent forward at s and s*(1 +/- 5 %)).  One s per condition uses all residues 20-80 of that condition,
including residues held out in some sequence-cluster splits (a single scalar; reported).

Offset mode (``--approach offset --anchor 19-21,71-76``, 2026-12-07): (bc, bh) stay at (0.35, 2.0) and one ln PF
offset delta per condition is set by matched median on the anchor residues (uniform frame weights, no clamp),
``jaxent.src.analysis.bv_calibration.calibrate_bv_median(mode="log_pf", approach="offset")``; the json entries
carry ``log_pf_offset`` = delta, which optimise_aSyn_conditions_BV.py applies through BV_offset_Model_Parameters
(log_k_offsets = [-delta], one global rate-offset group on BV_ForwardPass).  The check recomputes the anchor
median with the jaxent forward at delta.

Output: <out>/fixed_bv_params.json in the --fixed-bv-params layout of optimise_aSyn_conditions_BV.py
        {cond: {"0": {"000"|"001"|"002": {bv_bc, bv_bh, s, ...}}}}  (+ calibration.csv, calibration.png)

  python jaxent/examples/4_aSyn/fitting/calibrate_bv_scale_aSyn.py --out <OUT>_stage1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import jaxent.src.interfaces.topology as pt
from jaxent.src.analysis.bv_calibration import calibrate_bv_median
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters, BV_offset_Model_Parameters
from jaxent.src.models.HDX.forward import BV_ForwardPass

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "_aSyn"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
BC0, BH0 = 0.35, 2.0
CALIB_RANGE = (20, 80)
SPLITS = ("000", "001", "002")
BVREG_KEY = "0"  # run names carry bvreg0.0: no BV regulariser in the fixed-BV sweep


def jaxent_lnpf(mean_h, mean_a, bc, bh, log_pf_offset=None):
    """jaxent residue ln PF; log_pf_offset (delta) is applied as BV_offset_Model_Parameters.log_k_offsets = [-delta]
    with one global rate-offset group."""
    feats = BV_input_features(heavy_contacts=jnp.asarray(mean_h), acceptor_contacts=jnp.asarray(mean_a), k_ints=None)
    if log_pf_offset is None:
        params = BV_Model_Parameters(bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]))
        return np.asarray(BV_ForwardPass()(feats, params).log_Pf).reshape(-1)
    params = BV_offset_Model_Parameters(bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]),
                                        log_k_offsets=jnp.asarray([-float(log_pf_offset)]))
    fp = BV_ForwardPass(rate_offset_groups=np.ones((np.shape(mean_h)[0], 1)))
    return np.asarray(fp(feats, params).log_Pf).reshape(-1)


def parse_ranges(text):
    """'19-21,71-76' -> sorted residue numbers."""
    out = set()
    for part in text.split(","):
        lo, _, hi = part.strip().partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--features-dir", type=Path, default=DATA / "tris_MD" / "features")
    ap.add_argument("--approach", choices=("scale", "offset"), default="scale",
                    help="scale: s on residues 20-80 (least squares); offset: matched-median delta on --anchor")
    ap.add_argument("--anchor", default="19-21,71-76", help="offset mode: anchor residues, e.g. 19-21,71-76")
    args = ap.parse_args()
    if args.approach == "offset":
        return main_offset(args)
    args.out.mkdir(parents=True, exist_ok=True)

    feat = BV_input_features.load(str(args.features_dir / "features.npz"))
    top = pt.PTSerialiser.load_list_from_json(args.features_dir / "topology.json")
    fres = np.array([int(t.residues[0]) for t in top])
    mean_h = np.asarray(feat.heavy_contacts, float).mean(1)  # uniform weights
    mean_a = np.asarray(feat.acceptor_contacts, float).mean(1)
    p_all = jaxent_lnpf(mean_h, mean_a, BC0, BH0)
    ridx = {r: i for i, r in enumerate(fres)}

    rows, params = [], {}
    fig, axes = plt.subplots(len(CONDITIONS), 1, figsize=(9, 2.3 * len(CONDITIONS)), sharex=True)
    for ax, cond in zip(axes, CONDITIONS):
        y_all = np.asarray(np.load(DATA / f"aSyn_PF_{cond}.npz")["log_Pf"], float)
        tres = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")])
        keep = np.array([r in ridx for r in tres])
        tres, y_all = tres[keep], y_all[keep]
        m = (tres >= CALIB_RANGE[0]) & (tres <= CALIB_RANGE[1])
        p = p_all[[ridx[r] for r in tres[m]]]
        y = y_all[m]
        s = max(0.0, float(p @ y / (p @ p)))
        mse = lambda ss: float(np.mean((jaxent_lnpf(mean_h, mean_a, BC0 * ss, BH0 * ss)[[ridx[r] for r in tres[m]]] - y) ** 2))
        mse_s, mse_lo, mse_hi = mse(s), mse(s * 0.95), mse(s * 1.05)
        if not (mse_s <= mse_lo and mse_s <= mse_hi):
            raise RuntimeError(f"{cond}: s={s} is not the loss minimum ({mse_lo}, {mse_s}, {mse_hi})")
        pred_all = jaxent_lnpf(mean_h, mean_a, BC0 * s, BH0 * s)[[ridx[r] for r in tres]]
        rec = dict(condition=cond, s=s, bv_bc=BC0 * s, bv_bh=BH0 * s, n_res_calib=int(m.sum()),
                   rmse_20_80=mse_s ** 0.5, rmse_20_80_unscaled=float(np.sqrt(np.mean((p - y) ** 2))),
                   corr_20_80=float(np.corrcoef(p, y)[0, 1]), target_median_20_80=float(np.median(y)),
                   pred_median_20_80=float(np.median(s * p)), rmse_all=float(np.sqrt(np.mean((pred_all - y_all) ** 2))),
                   corr_all=float(np.corrcoef(pred_all, y_all)[0, 1]), n_res_all=int(len(tres)))
        rows.append(rec)
        params[cond] = {BVREG_KEY: {k: {**{kk: rec[kk] for kk in ("bv_bc", "bv_bh", "s")},
                                        "calibration": f"uniform weights, residues {CALIB_RANGE[0]}-{CALIB_RANGE[1]}, "
                                                       f"s = max(0, p.y/p.p) on (bc, bh) = ({BC0}, {BH0})"}
                                    for k in SPLITS}}
        ax.axvspan(*CALIB_RANGE, color="0.92", zorder=0)
        ax.plot(tres, y_all, "k.", ms=4, label="target ln PF")
        ax.plot(tres, pred_all, "-", color="#1f77b4", label=f"uniform Tris-MD, s = {s:.3f}")
        ax.set_ylabel("ln PF"); ax.set_title(f"{cond}: rmse 20-80 {rec['rmse_20_80']:.2f}, all {rec['rmse_all']:.2f}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("residue (grey = calibration range)")
    fig.tight_layout(); fig.savefig(args.out / "calibration.png", dpi=150); plt.close(fig)
    (args.out / "fixed_bv_params.json").write_text(json.dumps(params, indent=2))
    df = pd.DataFrame(rows); df.to_csv(args.out / "calibration.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))


def main_offset(args):
    """Matched-median ln PF offset per condition on the anchor residues (bc, bh fixed at the defaults)."""
    args.out.mkdir(parents=True, exist_ok=True)
    anchor = parse_ranges(args.anchor)
    feat = BV_input_features.load(str(args.features_dir / "features.npz"))
    top = pt.PTSerialiser.load_list_from_json(args.features_dir / "topology.json")
    fres = np.array([int(t.residues[0]) for t in top])
    H = np.asarray(feat.heavy_contacts, float)
    A = np.asarray(feat.acceptor_contacts, float)
    mean_h, mean_a = H.mean(1), A.mean(1)  # uniform weights
    ridx = {r: i for i, r in enumerate(fres)}
    p0_all = jaxent_lnpf(mean_h, mean_a, BC0, BH0)

    rows, params = [], {}
    fig, axes = plt.subplots(len(CONDITIONS), 1, figsize=(9, 2.3 * len(CONDITIONS)), sharex=True)
    for ax, cond in zip(axes, CONDITIONS):
        y_all = np.asarray(np.load(DATA / f"aSyn_PF_{cond}.npz")["log_Pf"], float)
        tres = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")])
        keep = np.array([r in ridx for r in tres])
        tres, y_all = tres[keep], y_all[keep]
        idx = np.array([ridx[r] for r in tres])
        m = np.isin(tres, anchor)
        if not m.any():
            raise RuntimeError(f"{cond}: no target residues in anchor {args.anchor}")
        cal = calibrate_bv_median(H[idx], A[idx], y_all, mask=m, mode="log_pf", approach="offset",
                                  bv_bc=BC0, bv_bh=BH0)
        delta = cal.delta
        pred_all = jaxent_lnpf(mean_h, mean_a, BC0, BH0, log_pf_offset=delta)[idx]
        if abs(np.median(pred_all[m]) - np.median(y_all[m])) > 1e-5:
            raise RuntimeError(f"{cond}: jaxent anchor median {np.median(pred_all[m])} != target {np.median(y_all[m])}")
        r2080 = (tres >= CALIB_RANGE[0]) & (tres <= CALIB_RANGE[1])
        res = pred_all - y_all
        rec = dict(condition=cond, log_pf_offset=delta, bv_bc=BC0, bv_bh=BH0, anchor=args.anchor,
                   n_res_anchor=int(m.sum()), anchor_residues=" ".join(map(str, tres[m])),
                   target_median_anchor=cal.target_median, pred_median_anchor=float(np.median(pred_all[m])),
                   uncal_median_anchor=cal.uncalibrated_median,
                   median_pred_minus_target_20_80=float(np.median(res[r2080])), rmse_20_80=float(np.sqrt(np.mean(res[r2080] ** 2))),
                   rmse_all=float(np.sqrt(np.mean(res ** 2))), corr_all=float(np.corrcoef(pred_all, y_all)[0, 1]),
                   n_res_all=int(len(tres)))
        rows.append(rec)
        params[cond] = {BVREG_KEY: {k: {"bv_bc": BC0, "bv_bh": BH0, "s": 1.0, "log_pf_offset": delta,
                                        "calibration": f"uniform weights, matched median on residues {args.anchor} "
                                                       f"(log_pf mode, no clamp), ln PF = {BC0} Nh + {BH0} Na + delta"}
                                    for k in SPLITS}}
        for lo, hi in [(min(g), max(g)) for g in _runs(anchor)]:
            ax.axvspan(lo - 0.5, hi + 0.5, color="#fde0c5", zorder=0)
        ax.plot(tres, y_all, "k.", ms=4, label="target ln PF")
        ax.plot(fres, p0_all + delta, "-", color="#1f77b4", label=f"uniform ensemble, delta = {delta:.2f}")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylabel("ln PF")
        ax.set_title(f"{cond}: median pred-target 20-80 {rec["median_pred_minus_target_20_80"]:+.2f}, rmse 20-80 "
                     f"{rec['rmse_20_80']:.2f}, all {rec['rmse_all']:.2f}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel(f"residue (shaded = anchor {args.anchor})")
    fig.tight_layout(); fig.savefig(args.out / "calibration.png", dpi=150); plt.close(fig)
    (args.out / "fixed_bv_params.json").write_text(json.dumps(params, indent=2))
    df = pd.DataFrame(rows); df.to_csv(args.out / "calibration.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns=["anchor_residues"]).round(4).to_string(index=False))


def _runs(residues):
    """Consecutive runs of sorted residue numbers."""
    runs, cur = [], [residues[0]]
    for r in residues[1:]:
        if r == cur[-1] + 1:
            cur.append(r)
        else:
            runs.append(cur); cur = [r]
    return runs + [cur]


if __name__ == "__main__":
    main()
