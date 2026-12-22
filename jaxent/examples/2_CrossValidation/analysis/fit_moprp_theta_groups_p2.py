"""Separate His64-region theta per residue group on MoPrP at the pooled p2(p1) weights (user, 2026-11-27).

The step-2 theta (+2.40, PROPKA His64) is one ln k offset shared by the 13 exPfact ln PF == 0 residues covered by
60-74 / 68-75 (62-65, 67-75).  Here theta is split into groups:
    theta1   one theta (the existing single offset, for reference)
    theta3   62-69 (60-74 only), 70-74 (both peptides), 75 (68-75 only)
    theta13  one theta per residue
and estimated two separate ways (user: "two separate fits"):

(A) measured uptake, cross-validated as fit_moprp_rate_models_p2_cv.py: bc 0.35 / bh 2.0 fixed, free o0 (global ln k
    offset, delta = -3.300 - o0) and one ln k offset per theta group (theta_g = 2.40 + o_g); ridge toward 0 in ln
    units, lambda in {0, 1e-4 ... 1e3} plus 0 itself; rule D per fold (fewest held-out Sidak flags, then min
    1/2 sum z^2; no ESS filter).  All 14 peptides, the four split types.
(B) exPfact residue ln PFs (data/_MoPrP/median.pfact, == 0 on all 13 residues): theta_r makes the model ln PF of
    residue r equal exPfact's.  With k = k_int e^{-delta} e^{theta} e^{-lnPF_BV}, the model ln PF relative to k_int is
    lnPF_BV,r + delta - theta_r, so theta_r = lnPF_BV,r + delta - lnPF_exPfact,r (delta -3.300); a group theta is the
    least-squares (equal-weight) mean over its residues.  lnPF_BV,r of the pooled ensemble, two definitions:
        mean_rate  -ln sum_i w_i exp(-lnPF_ri)   (protection of the weighted-mean exchange rate)
        mean_lnpf  sum_i w_i lnPF_ri             (frame-averaged BV ln PF)
    No splits: one value per residue (exPfact itself was fitted on all peptides).

  python .../fit_moprp_theta_groups_p2.py --campaign <abs campaign dir> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent/"fitting"/"jaxENT"/"run_moprp_recipe_sidecars.py"
ARM = "kl_hierCp1soft_p0_adam0.1_cal-poolhis-offset-frameuptake"
MODE = "frame_uptake"
SPLIT_TYPES = ("blocks", "sequence_cluster_stratified", "stratified_pairs", "sequence_cluster_pairs")
LAMBDAS = (0.0, *np.logspace(-4, 3, 15).tolist())
THETA3 = {"62-69": range(62, 70), "70-74": range(70, 75), "75": (75,)}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    R = load_module("R", RUNNER)
    S = load_module("S", HERE/"select_moprp_recipe_sidecars.py")
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_offset_uptake, pool_frames
    from jaxent.src.models.HDX.BV.features import BV_input_features
    import pandas as pd
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    camp = args.campaign
    prior = json.loads((camp/"bv_priors.json").read_text())["priors"]["cal-poolhis-offset"]

    E = {}
    for ens in R.ENSEMBLES:
        sc = S.Scorer(str(camp), ens)
        spec = R.build_specs(camp, ensembles=(ens,), arms=(ARM,), splits=(0,))[0]
        f = BV_input_features.load(str(spec.features_dir/f"features_{ens}.npz"))
        h, a, k = (np.asarray(x, float) for x in (f.heavy_contacts, f.acceptor_contacts, f.k_ints))
        if not (np.array_equal(h, sc.h) and np.array_equal(a, sc.a)):
            raise ValueError(f"{ens}: poolhis contacts differ from the scorer's")
        res = [t["residues"][0] for t in json.loads((spec.features_dir/f"topology_{ens}.json").read_text())["topologies"]]
        p2 = np.load(camp/"p0"/R.P2_VARIANT/f"logp0_{ens}.npz")["p0"]
        E[ens] = dict(sc=sc, h=h, a=a, k=k, p2=p2, res=res, G1=R.rate_offset_groups(spec))
    e0, e1 = (E[e] for e in R.ENSEMBLES)
    if not (np.array_equal(e0["k"], e1["k"]) and e0["res"] == e1["res"] and np.array_equal(e0["G1"], e1["G1"])):
        raise ValueError("k_int / residues / His64 group differ between ensembles")
    sc0, res, k = e0["sc"], e0["res"], e0["k"]
    for name in ("M", "y", "sig", "T"):
        if not np.array_equal(getattr(sc0, name), getattr(e1["sc"], name)):
            raise ValueError(f"{name} differs between ensembles")
    his = [int(r) for r in np.asarray(res)[e0["G1"][:, 1] > 0]]
    p_his = prior[R.ENSEMBLES[0]][MODE]["his_offset"]
    theta0 = float(p_his["theta"])
    if his != sorted(p_his["residues"]):
        raise ValueError("His64 group differs from bv_priors.json")
    # k_int composition check: ln(k / k_HDXrate) = 3.300 off the group, 3.300 + theta on it
    kd = dict(np.loadtxt(R.DATA/"hdxrate_poly_pD4p0_298K_min.dat"))
    lr = np.array([np.log(k[i]/kd[r]) for i, r in enumerate(res)])
    on = np.isin(res, his)
    delta = -float(np.median(lr[~on]))
    if abs(delta+3.300) > 1e-3 or np.abs(lr[on]-(-delta+theta0)).max() > 1e-3 or np.abs(lr[~on]+delta).max() > 1e-3:
        raise ValueError(f"k_int is not k_HDXrate e^(-delta) e^(theta on group): delta {delta}")
    print(f"k_int check: delta {delta:.3f}, theta {theta0:.4f} on {len(his)} residues {his}", flush=True)

    H, A, W = pool_frames([e0["h"], e1["h"]], [e0["a"], e1["a"]], [e0["p2"], e1["p2"]], mix=R.POOL_MIX)
    labels = list(sc0.labels)
    idx = {r: i for i, r in enumerate(res)}
    group_defs = {"theta1": {"62-75": his}, "theta3": {g: [r for r in rr if r in his] for g, rr in THETA3.items()},
                  "theta13": {str(r): [r] for r in his}}
    if sorted(sum(group_defs["theta3"].values(), [])) != his:
        raise ValueError("theta3 groups do not cover the His64 group exactly")

    def gmat(groups):
        G = np.zeros((len(res), 1+len(groups)))
        G[:, 0] = 1
        for j, rr in enumerate(groups.values()):
            G[[idx[r] for r in rr], 1+j] = 1
        return G

    # ---------- (B) exPfact residue ln PF
    lnpf = (R.BC*H+R.BH*A)                                            # (r, f) pooled frames
    from scipy.special import logsumexp
    wpos = W > 0
    mean_rate = -logsumexp(-lnpf[:, wpos], b=W[wpos][None], axis=1)
    mean_lnpf = lnpf@W
    pf = dict(np.loadtxt(R.DATA/"median.pfact"))
    rows_b = []
    for r in his:
        i = idx[r]
        rows_b.append(dict(residue=r, lnPF_exPfact=pf[r], lnPF_BV_mean_rate=mean_rate[i], lnPF_BV_mean_lnpf=mean_lnpf[i],
                           theta_mean_rate=mean_rate[i]+delta-pf[r], theta_mean_lnpf=mean_lnpf[i]+delta-pf[r],
                           peptides=",".join(labels[p] for p in np.flatnonzero(sc0.M[:, i]))))
    lnpf_res = pd.DataFrame(rows_b)
    lnpf_grp = []
    for model, groups in group_defs.items():
        for g, rr in groups.items():
            d = lnpf_res[lnpf_res.residue.isin(rr)]
            lnpf_grp.append(dict(model=model, group=g, n_res=len(rr), theta_mean_rate=d.theta_mean_rate.mean(),
                                 theta_mean_lnpf=d.theta_mean_lnpf.mean()))
    lnpf_grp = pd.DataFrame(lnpf_grp)

    # ---------- (A) measured uptake, cross-validated
    def zrows(P, rows):
        return ((sc0.y[rows]-P[rows])/sc0.sig[rows]).ravel()

    rows_c = []
    for model, groups in group_defs.items():
        G = gmat(groups)
        names = ["o0", *[f"theta[{g}]" for g in groups]]
        x0 = np.array([R.BC, R.BH, *np.zeros(G.shape[1])])
        free = np.array([False, False, *[True]*G.shape[1]])
        for split_type in SPLIT_TYPES:
            for kf, (split, held, tr, va) in enumerate(R.folds_for(camp, split_type, labels)):
                n_va = len(va)*sc0.y.shape[1]
                tn = S.t_n(n_va)
                cands = [("inf", x0)]
                for lam in LAMBDAS:
                    fit = fit_bv_offset_uptake(H, A, k, W, sc0.M, sc0.T, sc0.y, sc0.sig, G, x0=x0, free=free, rows=tr,
                                               mode=MODE, l2=lam)
                    if not fit.success:
                        raise RuntimeError(f"{model}/{split_type}/fold {kf}/lambda {lam}: {fit.message}")
                    cands.append((lam, fit.x))
                for lam, x in cands:
                    P = bv_uptake(x[0], x[1], H, A, k, W, sc0.M, sc0.T, MODE, rate_offset_groups=G, log_k_offsets=x[2:])
                    z_va = zrows(P, va)
                    par = dict(zip(names, x[2:]))
                    for g in groups:
                        par[f"theta[{g}]"] = theta0+par[f"theta[{g}]"]
                    rows_c.append(dict(model=model, split_type=split_type, fold=kf, split=split,
                                       val=",".join(labels[i] for i in va),
                                       his_peptides_in_train=",".join(l for l in ("60-74", "68-75")
                                                                      if labels.index(l) in tr) or "none",
                                       lam=lam, **par, train_chi2_cell=float(np.mean(zrows(P, tr)**2)),
                                       ho_chi2_cell=float(np.mean(z_va**2)), ho_F=float(0.5*np.sum(z_va**2)),
                                       ho_n=n_va, t_n=tn, ho_n_flags=int((np.abs(z_va) > tn).sum()),
                                       **S.gci_triple(z_va)))
            print(f"[{model}] {split_type} done", flush=True)
    cand = pd.DataFrame(rows_c)
    cand["lam_sort"] = cand["lam"].map(lambda v: np.inf if v == "inf" else float(v))
    picks = []
    for key, g in cand.groupby(["model", "split_type", "fold"], sort=False):
        d = g.sort_values(["ho_n_flags", "ho_F", "lam_sort"]).iloc[0]
        free_ = g[g.lam_sort == 0].iloc[0]
        dflt = g[g.lam_sort == np.inf].iloc[0]
        picks.append(dict(d.drop(["lam_sort"]).to_dict(), free_flags=free_.ho_n_flags, free_ho_chi2=free_.ho_chi2_cell,
                          default_flags=dflt.ho_n_flags, default_ho_chi2=dflt.ho_chi2_cell))
    picks = pd.DataFrame(picks)

    cand.drop(columns="lam_sort").to_csv(out/"uptake_candidates.csv", index=False)
    picks.to_csv(out/"uptake_picks.csv", index=False)
    lnpf_res.to_csv(out/"lnpf_residues.csv", index=False)
    lnpf_grp.to_csv(out/"lnpf_groups.csv", index=False)
    (out/"settings.json").write_text(json.dumps(dict(
        campaign=str(camp), p2=R.P2_VARIANT, features_arm=ARM, mode=MODE, pool_mix=list(R.POOL_MIX), delta=delta,
        theta0=theta0, his_residues=his, groups={m: {g: list(map(int, rr)) for g, rr in gs.items()}
                                                 for m, gs in group_defs.items()},
        lambdas=list(LAMBDAS)+["inf (o = 0)"], ridge_scale_ln=1.0, bv_fixed=[R.BC, R.BH],
        rule_D="fewest held-out Sidak flags, then min 1/2 sum z^2 (no ESS filter)"), indent=2))
    write_md(out, picks, lnpf_res, lnpf_grp, group_defs, theta0)
    print((out/"summary.md").read_text())


def write_md(out, picks, lnpf_res, lnpf_grp, group_defs, theta0):
    L = ["# θ per residue group at pooled p2(p1)", "",
         f"Current θ = {theta0:.2f} on all 13 residues. bc 0.35 / bh 2.0 fixed. All 14 peptides.", "",
         "## (A) Fit to measured uptake, cross-validated (rule D)", "",
         "Fold means of the picks (θ in absolute units, o0: δ = −3.300 − o0). Flags summed over folds, χ²/cell averaged; "
         "'default' = o0 = 0, every θ = 2.40; 'free' = λ = 0.", ""]
    for model, groups in group_defs.items():
        cols = ["o0", *[f"theta[{g}]" for g in groups]]
        L += [f"### {model}", "", "| split | folds | " + " | ".join(cols) +
              " | flags: pick / default / free | held-out χ²/cell: pick / default / free |",
              "|---|---|" + "---|"*len(cols) + "---|---|"]
        for st, g in picks[picks.model == model].groupby("split_type", sort=False):
            vals = " | ".join(f"{g[c].mean():+.2f} ± {g[c].std():.2f}" if c == "o0" else
                              f"{g[c].mean():.2f} ± {g[c].std():.2f}" for c in cols)
            L.append(f"| {st} | {len(g)} | {vals} | {g.ho_n_flags.sum()} / {g.default_flags.sum()} / "
                     f"{g.free_flags.sum()} | {g.ho_chi2_cell.mean():.2f} / {g.default_ho_chi2.mean():.2f} / "
                     f"{g.free_ho_chi2.mean():.2f} |")
        L.append("")
    L += ["## (B) Fit to exPfact residue lnPF (= 0 on all 13), no splits", "",
          "θ_r = lnPF_BV,r + δ − lnPF_exPfact,r with δ = −3.300; group θ = mean over its residues.", "",
          "| model | group | residues | θ (mean-rate lnPF) | θ (mean lnPF) |", "|---|---|---|---|---|"]
    for r in lnpf_grp.itertuples():
        L.append(f"| {r.model} | {r.group} | {r.n_res} | {r.theta_mean_rate:.2f} | {r.theta_mean_lnpf:.2f} |")
    L += ["", "Per residue:", "", "| residue | peptides | BV lnPF (mean rate) | BV lnPF (mean lnPF) | θ (mean rate) | "
          "θ (mean lnPF) |", "|---|---|---|---|---|---|"]
    for r in lnpf_res.itertuples():
        L.append(f"| {r.residue} | {r.peptides} | {r.lnPF_BV_mean_rate:.2f} | {r.lnPF_BV_mean_lnpf:.2f} | "
                 f"{r.theta_mean_rate:.2f} | {r.theta_mean_lnpf:.2f} |")
    (out/"summary.md").write_text("\n".join(L)+"\n")


if __name__ == "__main__":
    main()
