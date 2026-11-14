"""Forward-model consistency check: do the PROVIDED protection factors reproduce the measured uptake?

The reported protection factors are pushed through jaxent's BV uptake forward pass
(jaxent.src.models.HDX.forward.BV_uptake_ForwardPass, D_res(t) = 1 - exp(-k_int t / PF)), averaged over
each peptide's exchangeable residues (start+1..end, prolines excluded; the same residue sets the uptake
fits use), and compared with the measured S11 peptide uptake fractions.  No ensemble, no fitting.

The known ln PF is fed in as a single "frame" by putting it in the heavy-contact slot with bc = 1, bh = 0,
so the forward pass computes exactly ln PF -> uptake.

Two inputs:
  residue level : data/_aSyn/aSyn_PF_<cond>.npz (from extract_PF.py; the S10 fragment rates flattened onto
                  residues, PF_r = k_int,r / k_obs,r).
  peptide level : one PF per peptide from the S11 whole-peptide rate,
                  PF_p = mean_r k_int,r / k_obs,p, applied to every residue of the peptide
                  (HDfleX-style peptide PF).  k_obs,p uses the same unit convention as extract_PF.py.

Times: S11 grid 0.05, 0.1, 0.25, 0.5, 1, 10, 30 s (t_index 1..7; the last point, 60 or 300 s, is unknown
and the t = 0 point is identically 0).  Lysosomal uses an INFERRED time grid (see LYSOSOMAL_INFERRED_GRID_S).

Output: analysis/_forward_check_provided_pf_<date>/  (figures + tables).

  python jaxent/examples/4_aSyn/analysis/forward_check_provided_pf.py
"""
from __future__ import annotations

import argparse
import json
from datetime import date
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
from jaxent.src.models.HDX.forward import BV_uptake_ForwardPass

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "data" / "_aSyn"
UPTAKE = DATA / "uptake"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
T_INDEX = (1, 2, 3, 4, 5, 6, 7)
# Lysosomal: the SI gives no peptide time grid.  INFERRED grid (2026-11-12): with k_raw = 1000 k_exp / 250.15 s^-1
# one shared grid reproduces all 70 Lysosomal S11 curves (median rmse 0.18 Da vs 0.23 reported) and gives
# t1..t6 = 0.42, 0.80, 1.11, 10.26, 30.81, 294.5 s.  t7..t9 are on the plateau and unconstrained; the long
# points of the lysosomal pepmix run (998, 11972, 59858 s) are used for them.  Because the grid was inferred
# from the reported rates, the overall time scale of this check is not independent for Lysosomal.
T_INDEX_COND = {"Lysosomal": (1, 2, 3, 4, 5, 6, 7, 8, 9)}
LYSOSOMAL_INFERRED_GRID_S = (0.42, 0.80, 1.11, 10.26, 30.81, 294.5, 998.0, 11972.0, 59858.0)
LEVELS = ("residue", "peptide")
LEVEL_STYLE = {"residue": dict(color="#1f77b4", label="residue PFs"),
               "peptide": dict(color="#d62728", label="peptide PFs")}
TAIL_START = 114


def forward_uptake(ln_pf, k_int, times):
    """jaxent BV uptake forward pass on known ln PF (one frame): returns (n_times, n_residues)."""
    feats = BV_input_features(heavy_contacts=jnp.asarray(ln_pf)[:, None],
                              acceptor_contacts=jnp.zeros((len(ln_pf), 1)),
                              k_ints=jnp.asarray(k_int))
    params = BV_Model_Parameters(bv_bc=jnp.array(1.0), bv_bh=jnp.array(0.0), timepoints=jnp.asarray(times))
    out = BV_uptake_ForwardPass(frame_averaging_mode="rate").average_frames(feats, params, jnp.ones(1))
    return np.asarray(out.uptake)


def load_condition(cond, grids):
    z = np.load(DATA / f"aSyn_PF_{cond}.npz")
    top = pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")
    res = np.array([int(t.residues[0]) for t in top])
    ln_pf, k_int = np.asarray(z["log_Pf"], float), np.asarray(z["k_ints"], float)
    u = pd.read_csv(UPTAKE / f"{cond}_peptide_uptake.csv")
    ti = T_INDEX_COND.get(cond, T_INDEX)
    u = u[u.t_index.isin(ti)]
    peps = u.drop_duplicates("peptide_index").sort_values("peptide_index").reset_index(drop=True)
    y = u.pivot(index="peptide_index", columns="t_index", values="fraction")[list(ti)].to_numpy(float)
    sd = u.pivot(index="peptide_index", columns="t_index", values="fraction_sd")[list(ti)].to_numpy(float)
    times = (np.array(LYSOSOMAL_INFERRED_GRID_S) if cond == "Lysosomal"
             else np.array([grids["time_grid_s"][cond][i] for i in T_INDEX], float))
    raw = pd.read_csv(UPTAKE / "S11_fragment_uptake_raw.csv")
    raw = raw[(raw.condition == cond) & (raw.fragment == "peptide")]
    kexp = {(int(r.start), int(r.end)): float(r.k_exp) for r in raw.itertuples()}
    return res, ln_pf, k_int, peps, y, sd, times, kexp


def predict(cond, grids, undo):
    res, ln_pf, k_int, peps, y, sd, times, kexp = load_condition(cond, grids)
    ridx = {r: i for i, r in enumerate(res)}
    D_res = forward_uptake(ln_pf, k_int, times)                       # (T, R)
    pred = {lv: np.zeros_like(y) for lv in LEVELS}
    rows, cov = [], []
    for p, pep in peps.iterrows():
        rl = [int(x) for x in str(pep.residues).split()]
        idx = [ridx[r] for r in rl if r in ridx]
        cov.append(len(idx) / len(rl))
        pred["residue"][p] = D_res[:, idx].mean(1)
        k_obs = 1000.0 * kexp[(int(pep.start), int(pep.end))] / undo
        ln_pf_p = np.log(k_int[idx].mean() / k_obs)
        pred["peptide"][p] = forward_uptake(np.full(len(idx), ln_pf_p), k_int[idx], times).mean(1)
        rows.append(dict(condition=cond, label=pep.label, start=int(pep.start), end=int(pep.end), q=int(pep.q),
                         coverage=len(idx) / len(rl), lnPF_peptide=ln_pf_p,
                         lnPF_residue_mean=float(ln_pf[idx].mean()), k_obs_peptide_s=k_obs))
    return peps, y, sd, times, pred, pd.DataFrame(rows)


def per_residue_map(peps, resid_vals):
    """Average a per-peptide quantity onto residues (mean over covering peptides)."""
    lo, hi = 1, 140
    acc = np.zeros((hi + 1, resid_vals.shape[1])); n = np.zeros(hi + 1)
    for p, pep in peps.iterrows():
        for r in [int(x) for x in str(pep.residues).split()]:
            acc[r] += resid_vals[p]; n[r] += 1
    with np.errstate(invalid="ignore"):
        m = acc / n[:, None]
    return np.arange(lo, hi + 1), m[lo:]


def plot_condition(cond, peps, y, sd, times, pred, out):
    labels = peps.label.tolist()
    tl = [f"{t:g}s" for t in times]
    # 1) timepoint-wise residual distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, lv in zip(axes, LEVELS):
        r = pred[lv] - y
        ax.axhline(0, color="k", lw=0.8)
        ax.boxplot([r[:, j] for j in range(len(times))], tick_labels=tl, widths=0.6)
        for j in range(len(times)):
            tail = peps.start.to_numpy() >= TAIL_START
            ax.scatter(np.full((~tail).sum(), j + 1) + np.random.default_rng(j).uniform(-.15, .15, (~tail).sum()),
                       r[~tail, j], s=9, color=LEVEL_STYLE[lv]["color"], alpha=.6)
            ax.scatter(np.full(tail.sum(), j + 1), r[tail, j], s=16, marker="^", color="k", alpha=.7)
        rmse = np.sqrt((r ** 2).mean(0))
        for j, v in enumerate(rmse):
            ax.text(j + 1, ax.get_ylim()[1] if j else 0.5, "", fontsize=7)
        ax.set_title(f"{cond}: {LEVEL_STYLE[lv]['label']}  (RMSE per t: " + " ".join(f"{v:.2f}" for v in rmse) + ")",
                     fontsize=8.5)
        ax.set_xlabel("labelling time")
    axes[0].set_ylabel("predicted − observed uptake fraction\n(▲ = tail peptides start ≥ 114)")
    fig.tight_layout(); fig.savefig(out / f"{cond}_timepoint_residuals.png", dpi=160); plt.close(fig)

    # 2) sequence × time heatmaps (peptides sorted by start) + residue-mapped residual lines
    order = np.lexsort((peps.end.to_numpy(), peps.start.to_numpy()))
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], height_ratios=[1.35, 1])
    vmax = max(np.abs(pred[lv] - y).max() for lv in LEVELS)
    for k, lv in enumerate(LEVELS):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow((pred[lv] - y)[order], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(times)), tl, fontsize=7)
        ax.set_yticks(range(len(order)), [labels[i] for i in order], fontsize=6.5)
        ax.set_title(f"{LEVEL_STYLE[lv]['label']}: predicted − observed", fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[0, 2]), label="Δ uptake fraction (red = model exchanges too much)")
    cmap = plt.get_cmap("viridis")
    for k, lv in enumerate(LEVELS):
        ax = fig.add_subplot(gs[1, k])
        rr, m = per_residue_map(peps, pred[lv] - y)
        for j, t in enumerate(times):
            ax.plot(rr, m[:, j], color=cmap(j / (len(times) - 1)), lw=1.2, label=tl[j])
        ax.axhline(0, color="k", lw=0.7); ax.axvspan(TAIL_START, 140, color="0.9", zorder=0)
        ax.set_xlim(1, 140); ax.set_xlabel("residue"); ax.set_ylim(-vmax, vmax)
        ax.set_title("per residue (mean over covering peptides); grey = tail", fontsize=9)
        if k == 0:
            ax.set_ylabel("predicted − observed"); ax.legend(fontsize=7, ncol=4, loc="lower left")
    fig.suptitle(f"{cond}: provided PFs through the jaxent BV uptake forward model"
                 + (" (INFERRED time grid)" if cond == "Lysosomal" else ""), fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"{cond}_sequence_residuals.png", dpi=160); plt.close(fig)

    # 3) every peptide's curve
    n = len(peps); nc = 6; nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.1 * nr), sharex=True, sharey=True)
    tt = np.r_[0.0, times]
    for a, i in zip(axes.ravel(), order):
        a.errorbar(tt, np.r_[0, y[i]], yerr=np.r_[0, sd[i]], fmt="o", ms=3, color="k", lw=0.8)
        for lv in LEVELS:
            a.plot(tt, np.r_[0, pred[lv][i]], "-", color=LEVEL_STYLE[lv]["color"], lw=1.3)
        a.set_xscale("symlog", linthresh=0.05); a.set_title(labels[i], fontsize=8); a.set_ylim(-0.05, 1.1)
    for a in axes.ravel()[n:]:
        a.axis("off")
    axes.ravel()[0].legend(handles=[plt.Line2D([], [], color="k", marker="o", ls="", label="observed")] +
                           [plt.Line2D([], [], **LEVEL_STYLE[lv]) for lv in LEVELS], fontsize=6.5, loc="lower right")
    fig.supxlabel("time (s, symlog)"); fig.supylabel("uptake fraction")
    fig.tight_layout(); fig.savefig(out / f"{cond}_peptide_curves.png", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / f"_forward_check_provided_pf_{date.today():%Y%m%d}")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grids = json.loads((UPTAKE / "S11_time_grids.json").read_text())
    summary, peptab, long = [], [], []
    for cond in CONDITIONS:
        # extract_PF.py keeps the bradykinin normalisation for Extracellular/Intracellular (undo = 1) and removes
        # it for Lysosomal; the peptide-level k_obs follows the same convention.
        peps, y, sd, times, pred, tab = predict(cond, grids, undo=grids["norm_factor"][cond] if cond == "Lysosomal" else 1.0)
        plot_condition(cond, peps, y, sd, times, pred, args.out)
        for lv in LEVELS:
            r = pred[lv] - y
            tail = peps.start.to_numpy() >= TAIL_START
            summary.append(dict(condition=cond, level=lv, rmse=np.sqrt((r ** 2).mean()), bias=r.mean(),
                                rmse_nontail=np.sqrt((r[~tail] ** 2).mean()), bias_tail=r[tail].mean(),
                                chi2_per_point=np.mean((r / np.maximum(sd, np.nanmedian(sd))) ** 2),
                                **{f"bias_{t:g}s": v for t, v in zip(times, r.mean(0))},
                                **{f"rmse_{t:g}s": v for t, v in zip(times, np.sqrt((r ** 2).mean(0)))}))
            tab[f"rmse_{lv}"] = np.sqrt((r ** 2).mean(1)); tab[f"bias_{lv}"] = r.mean(1)
            for p in range(len(peps)):
                for j, t in enumerate(times):
                    long.append(dict(condition=cond, level=lv, label=peps.label[p], start=int(peps.start[p]),
                                     end=int(peps.end[p]), time_s=t, observed=y[p, j], sd=sd[p, j],
                                     predicted=pred[lv][p, j], residual=r[p, j]))
        peptab.append(tab)
        # diagnostic only: same check with the bradykinin normalisation removed from k_obs
        if cond in ("Extracellular", "Intracellular"):
            undo = grids["norm_factor"][cond]
            res, ln_pf, k_int, *_ = load_condition(cond, grids)
            peps_u, y_u, sd_u, times_u, pred_u, _ = predict(cond, grids, undo=undo)
            pred_u["residue"] = np.array([forward_uptake(ln_pf + np.log(undo), k_int, times_u)[:, [
                {r: i for i, r in enumerate(res)}[int(x)] for x in str(pp.residues).split()
                if int(x) in set(res)]].mean(1) for _, pp in peps_u.iterrows()])
            for lv in LEVELS:
                r = pred_u[lv] - y_u
                summary.append(dict(condition=cond, level=f"{lv} (bradykinin undone)", rmse=np.sqrt((r ** 2).mean()),
                                    bias=r.mean(), rmse_nontail=np.sqrt((r[peps_u.start.to_numpy() < TAIL_START] ** 2).mean()),
                                    bias_tail=r[peps_u.start.to_numpy() >= TAIL_START].mean(),
                                    chi2_per_point=np.mean((r / np.maximum(sd_u, np.nanmedian(sd_u))) ** 2),
                                    **{f"bias_{t:g}s": v for t, v in zip(times_u, r.mean(0))},
                                    **{f"rmse_{t:g}s": v for t, v in zip(times_u, np.sqrt((r ** 2).mean(0)))}))
    s = pd.DataFrame(summary)
    s.to_csv(args.out / "summary.csv", index=False)
    pd.concat(peptab).to_csv(args.out / "per_peptide.csv", index=False)
    pd.DataFrame(long).to_csv(args.out / "residuals_long.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
