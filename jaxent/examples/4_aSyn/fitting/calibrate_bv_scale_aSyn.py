"""Stage 1 of the residue-PF campaign: one BV scale s per condition, fitted on residues 20-80 with uniform
frame weights, then (bc, bh) = s * (0.35, 2.0) are pinned for the reweighting sweep.

Prediction: jaxent BV_ForwardPass (log_pf averaging, i.e. the residue-PF path used by
optimise_aSyn_conditions_BV.py) on the uniform-weight mean contacts of the ensemble.  Because ln PF is linear
in (bc, bh), scaling both by s scales the prediction: s = max(0, p.y / p.p) is the exact least-squares
optimum of the pipeline's hdx_pf_l2_loss restricted to residues 20-80 (verified numerically below with the
jaxent forward at s and s*(1 +/- 5 %)).  One s per condition uses all residues 20-80 of that condition,
including residues held out in some sequence-cluster splits (a single scalar; reported).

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
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters
from jaxent.src.models.HDX.forward import BV_ForwardPass

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "_aSyn"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
BC0, BH0 = 0.35, 2.0
CALIB_RANGE = (20, 80)
SPLITS = ("000", "001", "002")
BVREG_KEY = "0"  # run names carry bvreg0.0: no BV regulariser in the fixed-BV sweep


def jaxent_lnpf(mean_h, mean_a, bc, bh):
    feats = BV_input_features(heavy_contacts=jnp.asarray(mean_h), acceptor_contacts=jnp.asarray(mean_a), k_ints=None)
    params = BV_Model_Parameters(bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]))
    return np.asarray(BV_ForwardPass()(feats, params).log_Pf).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--features-dir", type=Path, default=DATA / "tris_MD" / "features")
    args = ap.parse_args()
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


if __name__ == "__main__":
    main()
