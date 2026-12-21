#!/usr/bin/env python3
"""Selection and recovery for the TeaA ISO recipe campaign (fitting/jaxENT/run_iso_recipe.py).

Per (ensemble, sigma, noise seed, split) the candidates are the uniform prior and the FINAL state of every S run.
Prediction: the campaign's own forward (BV_model standard uptake, frame_uptake, BV 0.35 / 2.0) on the candidate
weights; each final state is replay-checked against its saved val loss (1/2 mean r^2 with the trace-normalised
diag(1/sigma^2) precision, i.e. W = I for one sigma).

Held-out z = r / sigma over the val rows (residues, or peptides for --layout pepsin campaigns) x 5 timepoints
(sigma = the true noise SD), scored with
jaxent.src.analysis.gci_selection (Sidak flags, GCI T/S/Q, F = 1/2 sum z^2 + KL(w || u)).
Rules:
  ruleD_gci          ESS >= 10 %, fewest flags, then min F (GCI with the measured sigma)
  val_sigma_mse_min  min held-out mean z^2 (with one sigma, the same pick as min held-out MSE)
  val_mse_min        min held-out MSE, unweighted (2026-12-03; with one noise sigma per cell it is sigma^2 x the
                     held-out chi2/cell, so it picks the same candidate as val_sigma_mse_min)
References: prior (S = 0; the campaign's p0, uniform unless it was prepared with --prior-from) and oracle (best recovery among the candidates).
Recovery % = (1 - sqrt(JSD)) * 100 against open 40 / closed 60 / intermediate 0
(cluster_assignments_ISO_{BI,TRI}.csv; ISO_TRI's unassigned frames count as intermediate).
Layout (2026-12-03): the campaign's target layout (run_iso_recipe.campaign_layout). A target row predicts the mean
residue uptake over its trimmed residues (peptide_trim 1) present in the features, the pipeline's sparse map; for the
residue layout this is the single residue of the row.
Prior (2026-12-05): with a pooled p0 (run_iso_recipe --prior-from) the S = 0 candidate is p0 and KL / F use KL(w || p0);
ESS stays the Kish fraction of all frames.

  python jaxent/examples/1_IsoValidation_OMass/analysis/select_iso_recipe.py [--runs <campaign dir>]
Writes <campaign>/_selection/{candidates.csv, picks.csv, summary.csv, selection_paths.png}.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jaxent.examples.common.analysis.clustering import calculate_recovery_percentage
from jaxent.src.analysis.frame_weights import validated_frame_weight_simplex
from jaxent.src.analysis.gci_selection import heldout_scores, select_min, select_rule_d
from jaxent.src.custom_types.key import m_key
from jaxent.src.utils.hdf import load_optimization_history_from_file

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE / "fitting" / "jaxENT"))
import run_iso_recipe as R  # noqa: E402  (campaign definition: specs, paths, forward model)

ESS_MIN = 0.10
ESS_ACCEPT = 0.50
GT = {"intermediate": 0.0, "open": 0.4, "closed": 0.6}
STATE = {-1: "intermediate", 0: "open", 1: "closed"}
RULES = ("ruleD_gci", "val_sigma_mse_min")


def labels_for(ensemble):
    t = pd.read_csv(EXAMPLE / "data" / "_clustering_results" / f"cluster_assignments_{ensemble.upper()}.csv")
    return t[t.ensemble == ensemble.upper()].cluster_assignment.to_numpy(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=R.DEFAULT_OUTPUT)
    args = ap.parse_args()
    runs = args.runs.resolve()
    out = runs / "_selection"
    out.mkdir(parents=True, exist_ok=True)
    from jaxent.examples.common import loading
    model = R.configured_model()
    fwd = model.forward[m_key("HDX_peptide")]
    membership = {int(k): v for k, v in json.loads((runs / "datasplits" / "membership.json").read_text()).items()}
    specs = [s for s in R.build_specs(runs) if R.completed(s)]
    layout = R.campaign_layout(runs)
    print(f"{len(specs)} completed runs, layout {layout}")
    rows = []
    for ens in sorted({s.ensemble for s in specs}):
        with contextlib.redirect_stdout(io.StringIO()):
            features, topology = loading.load_features_and_topology(str(R.FEATURES), ens)
        fres = np.array([int(t.residues[0]) for t in topology])
        segs = np.loadtxt(R.TARGET / layout / "target_segs.txt", dtype=int, ndmin=2)
        # target row i -> mean over its trimmed residues (start+1 .. end) that are feature residues
        rowmap = np.zeros((len(segs), len(fres)))
        for i, (a, e) in enumerate(segs):
            hit = np.isin(fres, np.arange(a + 1, e + 1))
            if not hit.any():
                raise ValueError(f"{ens}: segment {a}-{e} has no feature residue")
            rowmap[i, hit] = 1.0 / hit.sum()
        labels = labels_for(ens)
        n = len(labels)
        if features.features_shape[-1] != n:
            raise ValueError(f"{ens}: {features.features_shape[-1]} frames vs {n} labels")

        def predict(w):
            up = np.asarray(fwd.average_frames(features, model.params, np.asarray(w, np.float32)).uptake)  # (T, R)
            return rowmap @ up.T                                                                        # (rows, T)

        for sigma in sorted({s.sigma for s in specs if s.ensemble == ens}):
            prior_paths = {s.prior_path for s in specs if s.ensemble == ens and s.sigma == sigma}
            if len(prior_paths) != 1:
                raise ValueError(f"{ens} sigma {sigma}: runs with different priors {prior_paths}")
            u = R.load_prior(prior_paths.pop(), n)   # p0 (uniform for a first-round campaign)
            log_p0 = np.log(u)
            pred_u = predict(u)
            for seed in sorted({s.seed for s in specs if s.ensemble == ens and s.sigma == sigma}):
                y = np.loadtxt(R.TARGET / R.noise_tag(sigma, seed, layout) / "target_dfrac.dat")
                for k in sorted({s.split_idx for s in specs if (s.ensemble, s.sigma, s.seed) == (ens, sigma, seed)}):
                    va = np.asarray(membership[k]["val"])
                    tr = np.asarray(membership[k]["train"])
                    key = dict(ensemble=ens, sigma=sigma, seed=seed, split=k)

                    def score(w, pred):
                        sc = heldout_scores(y[va], pred[va], np.full(y[va].shape, sigma), w, log_p0=log_p0,
                                            groups=np.repeat(va, y.shape[1]).reshape(y[va].shape))
                        pops = {STATE[i]: float(w[labels == i].sum()) for i in STATE}
                        train_chi2 = float(np.mean(((y[tr] - pred[tr]) / sigma) ** 2))   # fitted cells, chi2/cell
                        return dict(sc, train_chi2=train_chi2, rec=calculate_recovery_percentage(labels, w / w.sum(), GT, STATE),
                                    **{f"pop_{k_}": v for k_, v in pops.items()})
                    rows.append(dict(key, S=0.0, kind="prior", replay_val_err=np.nan, **score(u, pred_u)))
                    for s in specs:
                        if (s.ensemble, s.sigma, s.seed, s.split_idx) != (ens, sigma, seed, k):
                            continue
                        st = load_optimization_history_from_file(str(s.history_path)).states[-1]
                        w = np.asarray(validated_frame_weight_simplex(st.params.frame_weight_simplex), float)
                        w /= w.sum()
                        pred = predict(w)
                        replay = 0.5 * float(np.mean((pred[va] - y[va]) ** 2))
                        saved = float(np.ravel(st.losses.val_losses)[0])
                        rows.append(dict(key, S=s.S, kind="final", step=int(st.step), maxent_scaling=s.maxent_scaling,
                                         replay_val_err=replay - saved, run=s.run_id, **score(w, pred)))
                print(f"scored {ens} sigma {sigma:g} seed {seed}", flush=True)
    cand = pd.DataFrame(rows)
    cand.to_csv(out / "candidates.csv", index=False)
    print(f"max |replayed val loss - saved| = {cand.replay_val_err.abs().max():.2e}")

    picks = []
    for keys, g in cand.groupby(["ensemble", "sigma", "seed", "split"]):
        sel = {"ruleD_gci": select_rule_d(g, ESS_MIN), "val_sigma_mse_min": select_min(g, "ho_chi2"),
               "val_mse_min": select_min(g, "ho_mse"),
               "prior": g[g.kind == "prior"].index[0], "oracle": g.rec.idxmax()}
        for rule, i in sel.items():
            r = cand.loc[i]
            picks.append(dict(rule=rule, **dict(zip(("ensemble", "sigma", "seed", "split"), keys)),
                              **{c: r[c] for c in ("S", "kind", "ESS", "KL", "rec", "pop_open", "pop_closed",
                                                   "pop_intermediate", "ho_mse", "ho_chi2", "train_chi2", "n_flags", "gci_code", "F")},
                              ess_accept=bool(r.ESS >= ESS_ACCEPT)))
    pk = pd.DataFrame(picks)
    pk.to_csv(out / "picks.csv", index=False)
    summ = (pk.groupby(["ensemble", "sigma", "rule"])
            .agg(rec_mean=("rec", "mean"), rec_sd=("rec", "std"), rec_min=("rec", "min"),
                 n_ge95=("rec", lambda v: int((v >= 95).sum())), n=("rec", "size"), ESS_mean=("ESS", "mean"),
                 n_ess_accept=("ess_accept", "sum"), S_median=("S", "median"), flags_mean=("n_flags", "mean"))
            .reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(2).to_string(index=False))
    plot_paths(cand, pk, out)


def plot_paths(cand, pk, out):
    groups = list(cand.groupby(["ensemble", "sigma"]))
    fig, axes = plt.subplots(4, len(groups), figsize=(4.3 * len(groups), 10), squeeze=False, sharex=True)
    marks = {"ruleD_gci": ("o", "#d62728"), "val_sigma_mse_min": ("D", "#9467bd")}
    for j, ((ens, sigma), g) in enumerate(groups):
        s0 = g.S[g.S > 0].min() / 3
        for _, gs in g.groupby(["seed", "split"]):
            gs = gs.assign(x=gs.S.replace(0, s0)).sort_values("x"); x = gs.x
            for i, c in enumerate(("rec", "ESS", "ho_chi2", "n_flags")):
                axes[i, j].plot(x, gs[c], "-", color="0.65", lw=0.7)
        for rule, (mk, colr) in marks.items():
            p = pk[(pk.ensemble == ens) & (pk.sigma == sigma) & (pk.rule == rule)]
            for i, c in enumerate(("rec", "ESS", "ho_chi2", "n_flags")):
                axes[i, j].plot(p.S.replace(0, s0), p[c], mk, mfc="none", mec=colr, ms=7, label=rule if i == 0 else None)
        axes[0, j].set_title(f"{ens.upper()}  sigma {sigma:g}", fontsize=10)
        axes[0, j].axhline(95, color="k", lw=0.6, ls=":")
        axes[1, j].axhline(ESS_MIN, color="k", lw=0.6, ls=":")
        axes[3, j].set_xlabel("S (chi2/cell + KL/S); leftmost = uniform prior (S = 0)")
        for i in range(4):
            axes[i, j].set_xscale("log")
    for i, lab in enumerate(("recovery %", "ESS", "held-out chi2/cell", "held-out Sidak flags")):
        axes[i, 0].set_ylabel(lab)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("TeaA ISO recipe: grey = one (noise seed, split) path; markers = picks", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "selection_paths.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
