"""His64 charge offset scaled by distance, per frame, from PROPKA, at the pooled p2(p1) weights (user, 2026-11-28).

Replaces the single theta (+2.40 on the 13 exPfact ln PF == 0 residues) by a per-frame, per-residue offset
    theta_{r,i} = s * theta_i * f(d_{r,i}),
    theta_i = ln[(1 + 10^(pKa_U - pD)) / (1 + 10^(pKa_i - pD))]   (PROPKA frame i, pKa_U = 6.5, pD 4; exact His
              linkage at the labelling pD (user 2026-11-28); --theta-form approx gives ln10 (pKa_U - pKa_i), valid
              only for pD << pKa)
    f(d) = min(1, (d0_i / d) exp(-(d - d0_i) / lambda_D))                         (screened Coulomb)
d_{r,i}: amide N of residue r to the His64 imidazole ring centroid (CG ND1 CD2 CE1 NE2) in frame i; d0_i: the same for
His64's own amide (it gets the full PROPKA theta_i).  lambda_D = 3.04 A / sqrt(I [M]) at 25 C; I = 20 mM: Moulick et al.
2015 (PMC4646174) label in 20 mM sodium acetate, pD 4 (DCl), no salt -> Na+ 20, Cl- ~17, acetate- ~3 mM, I ~ 20 mM
(derived; the paper gives no ionic strength).  s = 1 is the pure PROPKA prediction.
Frames: data/_archived_MoPrP101/_cluster_MoPrP{,_filtered}/clusters/all_clusters.xtc on MoPrP_max_plddt_4334.pdb, 500
each in feature / frame-weight order (as propka_moprp_frames.py); PROPKA: analysis/_moprp_propka_20261122.

Residue sets: "13" (the exPfact ln PF == 0 residues, as the single theta) and "all" (every residue; distance decides).
The single theta is removed from k_int (k_int e^{-2.40} on the 13) and replaced by the map.

(A) measured uptake, cross-validated (bc 0.35 / bh 2.0 fixed; all 14 peptides; four split types; ridge sweep
    lambda {0, 1e-4 ... 1e3} plus x0; rule D per fold).  Models:
      theta1        o0 + single theta (reference, as fit_moprp_theta_groups_p2.py)
      dist<set>_s1  o0 free, s = 1 fixed
      dist<set>_s   o0 and s free (ridge toward s = 1, o0 = 0)
(B) exPfact residue ln PF (= 0 on the 13): model ln PF_r = -ln sum_i w_i exp(-(lnPF_BV,ri - theta_ri)) + delta (mean
    rate, delta -3.300) per residue at s = 1 and at the s that best matches exPfact (least squares over the 13),
    side by side with the exPfact-implied single-residue theta (fit_moprp_theta_groups_p2.py (B)).

  python .../fit_moprp_his_distance_p2.py --campaign <abs campaign dir> --output-dir <dir>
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
HIS = 64
RING = "CG ND1 CD2 CE1 NE2"
IONIC_STRENGTH_M = 0.020
PD = 4.0
LAMBDA_D = 3.04/np.sqrt(IONIC_STRENGTH_M)            # Angstrom, 25 C
PROPKA_DIR = HERE/"_moprp_propka_20261122"
DATA = HERE.parent/"data"
TOPOLOGY = DATA/"MoPrP_max_plddt_4334.pdb"
TRAJECTORIES = {"AF2_MSAss": DATA/"_archived_MoPrP101"/"_cluster_MoPrP"/"clusters"/"all_clusters.xtc",
                "AF2_filtered": DATA/"_archived_MoPrP101"/"_cluster_MoPrP_filtered"/"clusters"/"all_clusters.xtc"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def distances(ens, res):
    """(n_res, n_frames) amide N -> His64 ring centroid distance (NaN where a residue has no N), and d0 (n_frames,)."""
    import MDAnalysis as mda
    u = mda.Universe(str(TOPOLOGY), str(TRAJECTORIES[ens]))
    ring = u.select_atoms(f"resid {HIS} and name {RING}")
    if len(ring) != 5 or set(ring.resnames) != {"HIS"}:
        raise ValueError(f"resid {HIS} is not a histidine ring in {TOPOLOGY}")
    nat = {r: u.select_atoms(f"resid {r} and name N") for r in res}
    own = u.select_atoms(f"resid {HIS} and name N")
    D = np.full((len(res), len(u.trajectory)), np.nan)
    d0 = np.zeros(len(u.trajectory))
    for i, _ in enumerate(u.trajectory):
        c = ring.positions.mean(0)
        d0[i] = np.linalg.norm(own.positions[0]-c)
        for j, r in enumerate(res):
            if len(nat[r]):
                D[j, i] = np.linalg.norm(nat[r].positions[0]-c)
    return D, d0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--theta-form", choices=("exact", "approx"), default="exact")
    args = ap.parse_args()
    R = load_module("R", RUNNER)
    S = load_module("S", HERE/"select_moprp_recipe_sidecars.py")
    from jaxent.src.analysis.bv_calibration import bv_uptake, fit_bv_offset_uptake, pool_frames
    from jaxent.src.models.HDX.BV.features import BV_input_features
    from scipy.special import logsumexp
    import pandas as pd
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    camp = args.campaign
    pk = pd.read_csv(PROPKA_DIR/"pka_frames.csv")
    pk = pk[(pk.group == "HIS") & (pk.resid == HIS)]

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
        e = pk[pk.ensemble == ens].sort_values("frame")
        if list(e.frame) != list(range(h.shape[1])):
            raise ValueError(f"{ens}: PROPKA frames do not match the {h.shape[1]} feature frames")
        pku, pkn = e.model_pKa.to_numpy(), e.pKa.to_numpy()
        theta_i = (np.log1p(10**(pku-PD))-np.log1p(10**(pkn-PD)) if args.theta_form == "exact"
                   else np.log(10)*(pku-pkn))
        cache = out/f"distances_{ens}.npz"
        if cache.exists():
            z = np.load(cache)
            D, d0 = z["D"], z["d0"]
        else:
            D, d0 = distances(ens, res)
            np.savez(cache, D=D, d0=d0, residues=np.asarray(res))
        if D.shape != h.shape:
            raise ValueError(f"{ens}: {D.shape[1]} trajectory frames vs {h.shape[1]} feature frames")
        E[ens] = dict(sc=sc, h=h, a=a, k=k, p2=p2, res=res, G1=R.rate_offset_groups(spec), theta_i=theta_i, D=D,
                      d0=d0)
        print(f"{ens}: PROPKA theta_i mean {theta_i.mean():.3f} (sd {theta_i.std():.3f}); d0 mean {d0.mean():.2f} A",
              flush=True)
    e0, e1 = (E[e] for e in R.ENSEMBLES)
    if not (np.array_equal(e0["k"], e1["k"]) and e0["res"] == e1["res"] and np.array_equal(e0["G1"], e1["G1"])):
        raise ValueError("k_int / residues / His64 group differ between ensembles")
    sc0, res, kfeat = e0["sc"], e0["res"], e0["k"]
    for name in ("M", "y", "sig", "T"):
        if not np.array_equal(getattr(sc0, name), getattr(e1["sc"], name)):
            raise ValueError(f"{name} differs between ensembles")
    on13 = e0["G1"][:, 1] > 0
    his13 = [int(r) for r in np.asarray(res)[on13]]
    prior = json.loads((camp/"bv_priors.json").read_text())["priors"]["cal-poolhis-offset"]
    theta0 = float(prior[R.ENSEMBLES[0]][MODE]["his_offset"]["theta"])
    delta = -3.300
    k_base = kfeat*np.exp(-theta0*on13)                 # single theta removed
    H, A, W = pool_frames([e0["h"], e1["h"]], [e0["a"], e1["a"]], [e0["p2"], e1["p2"]], mix=R.POOL_MIX)
    Dp = np.concatenate([e0["D"], e1["D"]], axis=1)
    d0p = np.concatenate([e0["d0"], e1["d0"]])
    thp = np.concatenate([e0["theta_i"], e1["theta_i"]])
    fscale = np.minimum(1.0, (d0p[None]/Dp)*np.exp(-(Dp-d0p[None])/LAMBDA_D))
    fscale = np.nan_to_num(fscale, nan=0.0)
    maps = {"13": np.where(on13[:, None], thp[None]*fscale, 0.0), "all": thp[None]*fscale}
    labels = list(sc0.labels)

    # ---------- per-residue summary and (B) exPfact
    lnpf = R.BC*H+R.BH*A
    wp = W > 0

    def model_lnpf(Fmap, s):
        return -logsumexp(-(lnpf-s*Fmap)[:, wp], b=W[wp][None], axis=1)+delta

    pf = dict(np.loadtxt(R.DATA/"median.pfact"))
    idx13 = np.flatnonzero(on13)
    from scipy.optimize import minimize_scalar
    s_best = {}
    for key, Fm in maps.items():
        r = minimize_scalar(lambda s: float(np.sum((model_lnpf(Fm, s)[idx13]-np.array([pf[res[i]] for i in idx13]))**2)),
                            bounds=(0, 20), method="bounded")
        s_best[key] = float(r.x)
    prev = HERE/"_moprp_theta_groups_p2_20261127"/"lnpf_residues.csv"
    prevB = pd.read_csv(prev).set_index("residue") if prev.exists() else None
    rows_r = []
    lnpf_noθ = model_lnpf(np.zeros_like(lnpf), 0.0)
    for i, r in enumerate(res):
        if not (55 <= r <= 85):
            continue
        rows_r.append(dict(residue=r, in13=bool(on13[i]), d_mean=float(np.nansum(W*Dp[i])),
                           f_mean=float(W@fscale[i]), theta_eff_s1=float(lnpf_noθ[i]-model_lnpf(maps["all"], 1.0)[i]),
                           lnPF_exPfact=pf.get(r, np.nan),
                           lnPF_model_single_theta=float(lnpf_noθ[i]-(theta0 if on13[i] else 0.0)),
                           lnPF_model_13_s1=float(model_lnpf(maps["13"], 1.0)[i]),
                           lnPF_model_all_s1=float(model_lnpf(maps["all"], 1.0)[i]),
                           lnPF_model_13_sbest=float(model_lnpf(maps["13"], s_best["13"])[i]),
                           theta_exPfact_implied=(float(prevB.theta_mean_rate[r]) if prevB is not None and
                                                  r in prevB.index else np.nan)))
    resid_tab = pd.DataFrame(rows_r)

    # ---------- (A) uptake, cross-validated
    G1 = e0["G1"]
    Gg = G1[:, :1]                                       # global o0 only

    def zrows(P, rows):
        return ((sc0.y[rows]-P[rows])/sc0.sig[rows]).ravel()

    models = {"theta1": dict(k=kfeat, G=G1, F=None, x0=[R.BC, R.BH, 0.0, 0.0], free=[0, 0, 1, 1])}
    for key, Fm in maps.items():
        models[f"dist{key}_s1"] = dict(k=k_base, G=Gg, F=Fm[None], x0=[R.BC, R.BH, 0.0, 1.0], free=[0, 0, 1, 0])
        models[f"dist{key}_s"] = dict(k=k_base, G=Gg, F=Fm[None], x0=[R.BC, R.BH, 0.0, 1.0], free=[0, 0, 1, 1])
    rows_c = []
    for model, m in models.items():
        x0 = np.asarray(m["x0"], float)
        free = np.asarray(m["free"], bool)
        ng = m["G"].shape[1]

        def pred(x, m=m, ng=ng):
            return bv_uptake(x[0], x[1], H, A, m["k"], W, sc0.M, sc0.T, MODE, rate_offset_groups=m["G"],
                             log_k_offsets=x[2:2+ng], frame_offset_maps=m["F"],
                             frame_offset_coefs=x[2+ng:] if m["F"] is not None else None)
        for split_type in SPLIT_TYPES:
            for kf, (split, held, tr, va) in enumerate(R.folds_for(camp, split_type, labels)):
                n_va = len(va)*sc0.y.shape[1]
                tn = S.t_n(n_va)
                cands = [("inf", x0)]
                for lam in LAMBDAS:
                    fit = fit_bv_offset_uptake(H, A, m["k"], W, sc0.M, sc0.T, sc0.y, sc0.sig, m["G"], x0=x0, free=free,
                                               rows=tr, mode=MODE, l2=lam, frame_offset_maps=m["F"])
                    if not fit.success:
                        raise RuntimeError(f"{model}/{split_type}/fold {kf}/lambda {lam}: {fit.message}")
                    cands.append((lam, fit.x))
                for lam, x in cands:
                    z_va = zrows(pred(x), va)
                    par = dict(o0=float(x[2]))
                    if model == "theta1":
                        par["theta"] = theta0+float(x[3])
                    else:
                        par["s"] = float(x[2+ng])
                    rows_c.append(dict(model=model, split_type=split_type, fold=kf, val=",".join(labels[i] for i in va),
                                       lam=lam, **par, ho_chi2_cell=float(np.mean(z_va**2)),
                                       ho_F=float(0.5*np.sum(z_va**2)), ho_n=n_va, t_n=tn,
                                       ho_n_flags=int((np.abs(z_va) > tn).sum()), **S.gci_triple(z_va)))
            print(f"[{model}] {split_type} done", flush=True)
    cand = pd.DataFrame(rows_c)
    cand["lam_sort"] = cand["lam"].map(lambda v: np.inf if v == "inf" else float(v))
    picks = []
    for key, g in cand.groupby(["model", "split_type", "fold"], sort=False):
        d = g.sort_values(["ho_n_flags", "ho_F", "lam_sort"]).iloc[0]
        fr = g[g.lam_sort == 0].iloc[0]
        df = g[g.lam_sort == np.inf].iloc[0]
        picks.append(dict(d.drop("lam_sort").to_dict(), free_flags=fr.ho_n_flags, free_ho_chi2=fr.ho_chi2_cell,
                          x0_flags=df.ho_n_flags, x0_ho_chi2=df.ho_chi2_cell))
    picks = pd.DataFrame(picks)
    cand.drop(columns="lam_sort").to_csv(out/"uptake_candidates.csv", index=False)
    picks.to_csv(out/"uptake_picks.csv", index=False)
    resid_tab.to_csv(out/"residues.csv", index=False)
    (out/"settings.json").write_text(json.dumps(dict(
        campaign=str(camp), p2=R.P2_VARIANT, features_arm=ARM, mode=MODE, pool_mix=list(R.POOL_MIX), delta=delta,
        theta0_removed=theta0, his13=his13, his=HIS, ring=RING, ionic_strength_M=IONIC_STRENGTH_M,
        lambda_D_A=LAMBDA_D, theta_form=args.theta_form, pD=PD, d0="per-frame His64 amide N to ring centroid", propka=str(PROPKA_DIR),
        trajectories={k: str(v) for k, v in TRAJECTORIES.items()}, s_best_exPfact=s_best,
        lambdas=list(LAMBDAS)+["inf (x0)"]), indent=2))
    write_md(out, picks, resid_tab, s_best, theta0, args.theta_form)
    print((out/"summary.md").read_text())


def write_md(out, picks, rt, s_best, theta0, form):
    L = ["# His64 offset scaled by distance (PROPKA per frame)", "",
         ("θ_i = ln[(1 + 10^(6.5 − 4)) / (1 + 10^(pKa_i − 4))] (exact, pD 4)" if form == "exact" else
          "θ_i = ln10 (6.5 − pKa_i) (approximation)") + "; "
         f"θ_r,i = s · θ_i · min(1, (d0_i/d) e^(−(d − d0_i)/{LAMBDA_D:.1f} Å)); bc 0.35 / bh 2.0 fixed; "
         "all 14 peptides.", "",
         "## (A) Fit to measured uptake, cross-validated (rule D)", "",
         "Fold means of the picks; flags summed over folds, χ²/cell averaged. 'x0' = o0 = 0 with s = 1 (distance "
         f"models) or θ = {theta0:.2f} (theta1); 'free' = λ = 0.", "",
         "| model | split | folds | o0 | θ or s | flags: pick / x0 / free | held-out χ²/cell: pick / x0 / free |",
         "|---|---|---|---|---|---|---|"]
    for (m, st), g in picks.groupby(["model", "split_type"], sort=False):
        p = "theta" if m == "theta1" else "s"
        L.append(f"| {m} | {st} | {len(g)} | {g.o0.mean():+.2f} ± {g.o0.std():.2f} | {p} {g[p].mean():.2f} ± "
                 f"{g[p].std():.2f} | {g.ho_n_flags.sum()} / {g.x0_flags.sum()} / {g.free_flags.sum()} | "
                 f"{g.ho_chi2_cell.mean():.2f} / {g.x0_ho_chi2.mean():.2f} / {g.free_ho_chi2.mean():.2f} |")
    L += ["", "## (B) Per residue vs exPfact (mean-rate lnPF, δ −3.300)", "",
          f"s that best matches exPfact's 0 on the 13: residues '13' {s_best['13']:.2f}, 'all' {s_best['all']:.2f}.", "",
          "| residue | in 13 | ⟨d⟩ Å | ⟨f⟩ | θ_eff (s = 1) | exPfact-implied θ | exPfact lnPF | model lnPF: single θ / "
          "dist 13 s=1 / dist all s=1 / dist 13 s_best |", "|---|---|---|---|---|---|---|---|"]
    for r in rt.itertuples():
        L.append(f"| {r.residue} | {'yes' if r.in13 else ''} | {r.d_mean:.1f} | {r.f_mean:.2f} | {r.theta_eff_s1:.2f} | "
                 f"{r.theta_exPfact_implied:.2f} | {r.lnPF_exPfact:.2f} | {r.lnPF_model_single_theta:.2f} / "
                 f"{r.lnPF_model_13_s1:.2f} / {r.lnPF_model_all_s1:.2f} / {r.lnPF_model_13_sbest:.2f} |")
    (out/"summary.md").write_text("\n".join(L)+"\n")


if __name__ == "__main__":
    main()
