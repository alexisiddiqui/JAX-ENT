"""Selection for the aSyn residue-PF reweighting sweep (fixed, 20-80-calibrated BV): rule D / GCI vs val-MSE.

Candidates per (condition, split): the FINAL state of every maxent (S) run + the uniform prior.
Prediction: ln PF_w = jaxent BV_ForwardPass(bc, bh) [+ stage-1 log_pf_offset delta, offset campaigns] on the weighted
mean contacts (log_pf averaging, the path
optimise_aSyn_conditions_BV.py trains on); replay-checked against the saved val loss of each final state.

Held-out (val residues of the sequence_cluster split):
  z_r = (y_r - pred_r) / sigma_r,  sigma_r = max(SD_r/k_obs,r, median over the condition)  (data/_aSyn/aSyn_PF_sigma.csv)
  flags = #|z| > t_n(n_val)  (Sidak, alpha 0.05), GCI T_n/S_n/Q_n (alpha split three ways), F = 1/2 sum z^2 + KL(w||u)
Rules:
  ruleD_gci     : ESS >= 10 %, fewest flags, then min F            (MoPrP rule D)
  ruleD_gci_ens : the same with sigma_r^2 -> sigma_r^2 + Var_frames(ln PF_r) / N_eff  (MoPrP GCI form
                  Sigma = D_exp + lambda C_ens, lambda = 1/N_eff; default N_eff = the replicate bracket in
                  analysis/_ensemble_neff_20261113/neff_table.csv; C_ens diag from the per-frame scaled-BV ln PF)
  val_mse_min   : min held-out MSE in ln PF (sigma-free)            (manuscript selection)
  val_sigma_mse_min : min held-out sigma-weighted MSE = mean z^2 (measured, floored sigma); same argmin as the
                  trace-normalised hdx_pf_sigma_l2_loss val loss
Residue values are fragment rates spread over the residues they cover, so residue flags are not independent;
'seg_flags' counts flagged fragment segments (residues sharing one k_obs) as a diagnostic.

Writes <out>/_extracted/<rule>/<cond>_MSE_sequence_cluster_split<k>_selected.npz (frame_weights),
the layout plot_feature_distributions_aSyn_conditions.py reads, plus candidates.csv, picks.csv and plots.

  python jaxent/examples/4_aSyn/analysis/select_asyn_residue_pf.py --runs <sweep dir> --stage1 <sweep dir>_stage1
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import jaxent.src.interfaces.topology as pt
from jaxent.src.analysis.frame_weights import validated_frame_weight_simplex
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters, BV_offset_Model_Parameters
from jaxent.src.models.HDX.forward import BV_ForwardPass
from jaxent.src.utils.hdf import load_optimization_history_from_file

HERE = Path(__file__).resolve().parent
EX = HERE.parent
from jaxent.src.analysis.gci_selection import heldout_scores, select_min, select_rule_d  # noqa: E402

DATA = EX / "data" / "_aSyn"
SPLITS_DIR = EX / "fitting" / "_datasplits"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
SPLIT_TYPE = "sequence_cluster"
ESS_MIN = 0.10
RULES = ("ruleD_gci", "ruleD_gci_ens", "val_mse_min", "val_sigma_mse_min")
NEFF_TABLE = HERE / "_ensemble_neff_20261113" / "neff_table.csv"
RUN_RE = None  # set in main from --loss / --split-type
CALIB = (20, 80)


def jaxent_lnpf(H, A, w, bc, bh, delta=0.0):
    """jaxent residue ln PF on the w-weighted mean contacts; delta = stage-1 ln PF offset (log_pf_offset), applied
    as BV_offset_Model_Parameters.log_k_offsets = [-delta] with one global rate-offset group (0 = no offset)."""
    feats = BV_input_features(heavy_contacts=jnp.asarray(H @ w), acceptor_contacts=jnp.asarray(A @ w), k_ints=None)
    if not delta:
        params = BV_Model_Parameters(bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]))
        return np.asarray(BV_ForwardPass()(feats, params).log_Pf).reshape(-1)
    params = BV_offset_Model_Parameters(bv_bc=jnp.asarray([bc]), bv_bh=jnp.asarray([bh]),
                                        log_k_offsets=jnp.asarray([-float(delta)]))
    fp = BV_ForwardPass(rate_offset_groups=np.ones((H.shape[0], 1)))
    return np.asarray(fp(feats, params).log_Pf).reshape(-1)


def split_residues(cond, split, part):
    top = pt.PTSerialiser.load_list_from_json(SPLITS_DIR / cond / SPLIT_TYPE / f"split_{split}" / f"{part}_topology.json")
    vals = pd.read_csv(SPLITS_DIR / cond / SPLIT_TYPE / f"split_{split}" / f"{part}_dfrac.csv")["0"].to_numpy(float)
    return np.array([int(t.residues[0]) for t in top]), vals


def replay_val(pred_va, y_va, sig_va, weighted):
    """The saved val loss: hdx_pf_l2_loss (mean r^2) or hdx_pf_sigma_l2_loss (r^T W r / n, W = diag(1/sigma^2)
    trace-normalised over the val residues, as the loader does)."""
    r = pred_va - y_va
    if not weighted:
        return float(np.mean(r ** 2))
    w = 1.0 / sig_va ** 2
    w = w * len(w) / w.sum()
    return float(np.sum(w * r ** 2) / len(r))


def segments(cond):
    """Fragment segment id per residue: consecutive residues sharing one reported k_obs."""
    ko = pd.read_csv(DATA / "aSyn_k_obs.csv", skiprows=1)
    col = cond.replace("_", " ") if cond.replace("_", " ") in ko.columns else cond
    v = ko[col].to_numpy(float); r = ko["Amino acid residues"].astype(int).to_numpy()
    seg = np.cumsum(np.r_[True, v[1:] != v[:-1]])
    return dict(zip(r, seg))


def score(w, pred, y_tr, i_tr, y_va, i_va, sig_va, seg_va, sig_ens_va=None):
    out = _score(w, pred, y_tr, i_tr, y_va, i_va, sig_va, seg_va)
    if sig_ens_va is not None:
        e = _score(w, pred, y_tr, i_tr, y_va, i_va, sig_ens_va, seg_va)
        out.update({f"{k}_ens": e[k] for k in ("ho_chi2", "ho_n_flags", "seg_flags", "F", "ho_maxabsz", "T_n", "S_n",
                                                "Q_n", "gci_code")})
    return out


def _score(w, pred, y_tr, i_tr, y_va, i_va, sig_va, seg_va):
    """Library held-out scores (jaxent.src.analysis.gci_selection), keeping this script's column names."""
    s = heldout_scores(y_va, pred[i_va], sig_va, w, groups=seg_va)
    out = dict(ESS=s["ESS"], KL=s["KL"], ho_mse=s["ho_mse"], train_mse=float(np.mean((pred[i_tr] - y_tr) ** 2)),
               ho_chi2=s["ho_chi2"], ho_n_flags=s["n_flags"], seg_flags=s["group_flags"], t_n=s["t_n"],
               n_val=s["n_cells"], F=s["F"], ho_maxabsz=s["max_abs_z"])
    out.update({k: s[k] for k in ("T_n", "S_n", "Q_n", "gci_code", "gci_tT", "gci_thrS", "gci_thrQ")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--stage1", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--features-dir", type=Path, default=DATA / "tris_MD" / "features")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--split-type", default="sequence_cluster")
    ap.add_argument("--loss", default="MSE", help="loss tag in the run names (MSE or SigmaMSE)")
    ap.add_argument("--ens-neff", type=float, default=None,
                    help="N_eff for the ensemble term of ruleD_gci_ens (default: replicate bracket in NEFF_TABLE)")
    args = ap.parse_args()
    n_eff = args.ens_neff if args.ens_neff is not None else float(
        pd.read_csv(NEFF_TABLE).query("method.str.startswith('replicate')", engine="python").N_eff.iloc[0])
    print(f"ensemble term: Var_frames(ln PF) / N_eff, N_eff = {n_eff:.3f}")
    global SPLIT_TYPE, RUN_RE
    SPLIT_TYPE = args.split_type
    RUN_RE = re.compile(rf"^(?P<cond>.+)_{args.loss}_{re.escape(SPLIT_TYPE)}_split(?P<split>\d{{3}})_maxent(?P<S>[\d.]+)_bvreg")
    weighted = args.loss == "SigmaMSE"
    out = args.out or args.runs / "_selection"
    out.mkdir(parents=True, exist_ok=True)
    conds = [c for c in args.conditions.split(",") if c]

    feat = BV_input_features.load(str(args.features_dir / "features.npz"))
    H = np.asarray(feat.heavy_contacts, np.float64); A = np.asarray(feat.acceptor_contacts, np.float64)
    F_ = H.shape[1]
    fres = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(args.features_dir / "topology.json")])
    ridx = {r: i for i, r in enumerate(fres)}
    fixed = json.loads((args.stage1 / "fixed_bv_params.json").read_text())
    sigma = pd.read_csv(DATA / "aSyn_PF_sigma.csv", index_col=0)
    u = np.full(F_, 1.0 / F_)

    rows, preds = [], {}
    for cond in conds:
        sg = sigma[cond].dropna(); floor = float(np.median(sg[sg > 0]))
        seg = segments(cond)
        files = sorted((args.runs / SPLIT_TYPE).glob(f"{cond}_{args.loss}_{SPLIT_TYPE}_split*_results.hdf5"))
        splits = sorted({RUN_RE.match(f.name).group("split") for f in files})
        for split in splits:
            r_tr, y_tr = split_residues(cond, split, "train"); r_va, y_va = split_residues(cond, split, "val")
            i_tr = np.array([ridx[r] for r in r_tr]); i_va = np.array([ridx[r] for r in r_va])
            sig_va = np.maximum(np.array([sigma.loc[r, cond] for r in r_va], float), floor)
            seg_va = np.array([seg[r] for r in r_va])
            fx = next(iter(fixed[cond].values()))[split]
            bc, bh = float(fx["bv_bc"]), float(fx["bv_bh"])
            delta = float(fx.get("log_pf_offset", 0.0))
            var_frames = np.var(bc * H[i_va] + bh * A[i_va], axis=1, ddof=1)   # diag C_ens (scaled BV ln PF)
            sig_ens_va = np.sqrt(sig_va ** 2 + var_frames / n_eff)
            pred0 = jaxent_lnpf(H, A, u, bc, bh, delta)
            preds[(cond, split, "prior")] = pred0
            rows.append(dict(condition=cond, split=split, S=0.0, kind="prior", run="uniform", bv_bc=bc, bv_bh=bh,
                             log_pf_offset=delta,
                             replay_val_err=np.nan, **score(u, pred0, y_tr, i_tr, y_va, i_va, sig_va, seg_va, sig_ens_va)))
            for f in files:
                m = RUN_RE.match(f.name)
                if m.group("split") != split:
                    continue
                hist = load_optimization_history_from_file(str(f))
                st = hist.states[-1]
                w = np.asarray(validated_frame_weight_simplex(st.params.frame_weight_simplex), float); w /= w.sum()
                mp = st.params.model_parameters[0]
                bc_r, bh_r = float(np.ravel(mp.bv_bc)[0]), float(np.ravel(mp.bv_bh)[0])
                if abs(bc_r - bc) > 1e-5 or abs(bh_r - bh) > 1e-5:
                    raise RuntimeError(f"{f.name}: BV params ({bc_r}, {bh_r}) differ from stage 1 ({bc}, {bh})")
                offs = np.ravel(getattr(mp, "log_k_offsets", np.zeros(0)))
                off_r = -float(offs[0]) if offs.size else 0.0
                if abs(off_r - delta) > 1e-5:
                    raise RuntimeError(f"{f.name}: ln PF offset {off_r} differs from stage 1 ({delta})")
                pred = jaxent_lnpf(H, A, w, bc, bh, delta)
                sc = score(w, pred, y_tr, i_tr, y_va, i_va, sig_va, seg_va, sig_ens_va)
                saved_val = float(np.ravel(st.losses.val_losses)[0])
                key = (cond, split, f"S{float(m.group('S')):g}")
                preds[key] = pred
                rows.append(dict(condition=cond, split=split, S=float(m.group("S")), kind="final", run=f.stem,
                                 bv_bc=bc, bv_bh=bh, log_pf_offset=delta, step=int(st.step),
                                 replay_val_err=replay_val(pred[i_va], y_va, sig_va, weighted) - saved_val,
                                 weights_file=str(f), **sc))
                np.save(out / f"_w_{cond}_{split}_S{float(m.group('S')):g}.npy", w.astype(np.float32))
            np.save(out / f"_w_{cond}_{split}_S0.npy", u.astype(np.float32))
    cand = pd.DataFrame(rows)
    cand.to_csv(out / "candidates.csv", index=False)
    bad = cand[cand.kind == "final"].replay_val_err.abs().max()
    print(f"max |replayed val MSE - saved val loss| = {bad:.2e}")

    picks = []
    for (cond, split), g in cand.groupby(["condition", "split"]):
        sel = {"ruleD_gci": select_rule_d(g, ESS_MIN, flags="ho_n_flags", F="F"),
               "ruleD_gci_ens": select_rule_d(g, ESS_MIN, flags="ho_n_flags_ens", F="F_ens"),
               "val_mse_min": select_min(g, "ho_mse"), "val_sigma_mse_min": select_min(g, "ho_chi2")}
        for rule, i in sel.items():
            r = cand.loc[i]
            picks.append(dict(rule=rule, **{k: r[k] for k in ("condition", "split", "S", "kind", "ESS", "KL", "ho_mse",
                                                               "train_mse", "ho_chi2", "ho_n_flags", "seg_flags", "n_val",
                                                               "T_n", "S_n", "Q_n", "gci_code", "F", "ho_chi2_ens",
                                                               "ho_n_flags_ens", "seg_flags_ens", "gci_code_ens",
                                                               "F_ens")}, n_eff=n_eff))
            d = out / "_extracted" / rule; d.mkdir(parents=True, exist_ok=True)
            w = np.load(out / f"_w_{cond}_{split}_S{r.S:g}.npy")
            np.savez(d / f"{cond}_{args.loss}_{SPLIT_TYPE}_split{split}_selected.npz", frame_weights=w[None, :], S=r.S,
                     rule=rule, bv_bc=np.atleast_1d(r.bv_bc), bv_bh=np.atleast_1d(r.bv_bh),
                     log_pf_offset=np.atleast_1d(r.log_pf_offset))
    pk = pd.DataFrame(picks)
    pk.to_csv(out / "picks.csv", index=False)
    pd.set_option("display.width", 250)
    print(pk.round(3).to_string(index=False))
    plot_paths(cand, pk, out)
    plot_profiles(cand, pk, preds, conds, fres, out)


def plot_paths(cand, pk, out):
    conds = list(dict.fromkeys(cand.condition))
    fig, axes = plt.subplots(3, len(conds), figsize=(4.2 * len(conds), 8.5), squeeze=False, sharex=True)
    marks = {"ruleD_gci": ("o", "#d62728"), "ruleD_gci_ens": ("^", "#2ca02c"), "val_mse_min": ("s", "#1f77b4"),
             "val_sigma_mse_min": ("D", "#9467bd")}
    for j, cond in enumerate(conds):
        g = cand[cand.condition == cond]
        for split, gs in g.groupby("split"):
            gs = gs.sort_values("S"); x = gs.S.replace(0, gs.S[gs.S > 0].max() * 3)  # prior plotted at the right
            for i, col in enumerate(("ho_mse", "ho_n_flags", "ESS")):
                axes[i, j].plot(x, gs[col], "-", color="0.6", lw=0.8)
                axes[i, j].plot(x, gs[col], ".", color="0.4", ms=3)
            axes[1, j].plot(x, gs.ho_n_flags_ens, "--", color="#2ca02c", lw=0.8)
            for rule, (mk, colr) in marks.items():
                p = pk[(pk.condition == cond) & (pk.split == split) & (pk.rule == rule)].iloc[0]
                px = p.S if p.S > 0 else gs.S[gs.S > 0].max() * 3
                for i, col in enumerate(("ho_mse", "ho_n_flags", "ESS")):
                    col = "ho_n_flags_ens" if (rule == "ruleD_gci_ens" and col == "ho_n_flags") else col
                    axes[i, j].plot(px, p[col], mk, mfc="none", mec=colr, ms=8, mew=1.5)
        axes[0, j].set_title(cond, fontsize=10)
        for i, lab in enumerate(("held-out MSE (ln PF)²", "held-out Šidák flags\n(green dashed: with ensemble term)", "ESS")):
            axes[i, j].set_xscale("log"); axes[0, j].set_ylabel(lab) if False else None
            if j == 0:
                axes[i, j].set_ylabel(lab)
        axes[2, j].axhline(ESS_MIN, color="k", lw=0.6, ls=":")
        axes[2, j].set_xlabel("S (KL weight 1/S); rightmost = uniform prior")
    axes[0, 0].legend(handles=[plt.Line2D([], [], marker=m, ls="", mfc="none", mec=c, label=r) for r, (m, c) in marks.items()],
                      fontsize=8)
    fig.tight_layout(); fig.savefig(out / "selection_paths.png", dpi=140); plt.close(fig)


def plot_profiles(cand, pk, preds, conds, fres, out):
    fig, axes = plt.subplots(len(conds), 1, figsize=(10, 2.6 * len(conds)), sharex=True, squeeze=False)
    for ax, cond in zip(axes[:, 0], conds):
        y = np.asarray(np.load(DATA / f"aSyn_PF_{cond}.npz")["log_Pf"], float)
        tr = np.array([int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(DATA / f"aSyn_PF_{cond}.json")])
        ax.axvspan(*CALIB, color="0.93", zorder=0)
        ax.plot(tr, y, "k.", ms=4, label="target")
        splits = sorted(set(cand[cand.condition == cond].split))
        ax.plot(fres, np.mean([preds[(cond, s, "prior")] for s in splits], 0), "-", color="0.5", lw=1, label="uniform")
        for rule, colr in (("ruleD_gci", "#d62728"), ("ruleD_gci_ens", "#2ca02c"), ("val_mse_min", "#1f77b4"),
                            ("val_sigma_mse_min", "#9467bd")):
            p = pk[(pk.condition == cond) & (pk.rule == rule)]
            curves = [preds[(cond, r.split, "prior" if r.S == 0 else f"S{r.S:g}")] for r in p.itertuples()]
            ax.plot(fres, np.mean(curves, 0), "-", color=colr, lw=1.3,
                    label=f"{rule} (S: {', '.join(f'{v:g}' for v in p.S)}; ESS {p.ESS.mean():.2f})")
        ax.set_ylabel("ln PF"); ax.set_title(cond, fontsize=9); ax.legend(fontsize=7, ncol=2, loc="upper left")
    axes[-1, 0].set_xlabel("residue (grey = BV calibration range 20-80; curves = mean over the 3 split picks)")
    fig.tight_layout(); fig.savefig(out / "profiles.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
