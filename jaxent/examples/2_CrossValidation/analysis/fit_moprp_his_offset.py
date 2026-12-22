#!/usr/bin/env python3
"""His64 (mouse His186) rate offset for peptides 60-74 / 68-75 from the reweighted ensembles  (2026-11-22).

Step 2 of the MoPrP narrative (docs/moprp_bv_prior_20261116 section 14): after reweighting WITHOUT 60-74 / 68-75
(step 1), predict those two peptides from the reweighted ensembles and fit one ln k offset theta for the amides
around the charged His64, then compare it with a PROPKA-based estimate.

Ensemble: for each ensemble, the rule-D picks (pool 'final') of --arm averaged over folds (user, 2026-11-22), then
the two ensembles pooled with masses --mix (default 50/50); the pooled prediction is the mixture's uptake
sum_e mix_e D_e w_e (user, 2026-11-22: fit on the pooled mixture).  Each ensemble keeps its arm's k_int (the
calibrated BV offset) and BV parameters.

Region (option a, user 2026-11-22): theta multiplies k_int (k -> k e^theta, ln PF -> ln PF - theta) for every residue
covered by the two peptides' sparse-map rows (62-75); no kept peptide covers these residues.

Estimates of theta:
  free        argmin chi2(theta), chi2 over both peptides' timepoints, z = (y - pred)/sigma_pep; s = sqrt(2/chi2'')
  per peptide the same for each peptide alone; per ensemble: the same with one ensemble's weights (diagnostic)
  PROPKA      theta_P = ln10 (pKa_U - pKa_N) for His64 (thermodynamic linkage at pD 4, below both pKas: protonation
              destabilises the folded state by 2.303 RT (pKa_U - pKa_N)); pKa_U = PROPKA's model pKa (6.50),
              pKa_N from each frame (propka_moprp_frames.py) averaged with the pooled weights:
                mean     ln10 (pKa_U - sum_i w_i pKa_i)
                binding  ln10 (pKa_U - log10 sum_i w_i 10^pKa_i)  (ensemble binding polynomial, pH << pKa)
              sigma_P = ln10 x --propka-error (default 1 pKa unit, a typical PROPKA His accuracy; an assumption)
  Gaussian    argmin chi2(theta)/2 + (theta - theta_P,binding)^2 / (2 sigma_P^2); tension (free - P)/sqrt(s^2+sP^2)
Also reported: PROPKA's whole-protein folding free energy change pH 4 vs 7 under the same weights, in ln PF units
(a physical cross-check on the size of the global offset b0, not used).

  python jaxent/examples/2_CrossValidation/analysis/fit_moprp_his_offset.py --campaign <ABS campaign> --run <sel dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_moprp_peptide_push as DIAG  # noqa: E402

SEL, R = DIAG.SEL, DIAG.R
LN10 = np.log(10.0)
RT_KCAL = R.RT_KCAL
HIS = 64


class Pooled:
    """Pooled prediction of chosen peptides with a ln k offset theta on a residue set."""

    def __init__(self, parts, peptides, region):
        # parts: list of (mix, Problem, w); peptides: dexp rows; region: residue column indices
        self.parts, self.rows, self.region = parts, list(peptides), np.asarray(region)
        pb0 = parts[0][1]
        self.y, self.sig, self.T, self.M = pb0.y[self.rows], pb0.sig[self.rows], pb0.T, pb0.M[self.rows]

    def pred(self, theta, parts=None):
        out = 0.0
        for mix, pb, w in (parts or self.parts):
            K = pb.Kr.copy()
            K[self.region] *= np.exp(theta)
            U = 1-np.einsum("rft,f->rt", np.exp(-K[:, :, None]*self.T[None, None, :]), w)
            out = out+mix*(self.M@U)
        return out

    def z(self, theta, parts=None):
        return (self.y-self.pred(theta, parts))/self.sig[:, None]

    def chi2(self, theta, rows=None, parts=None):
        z = self.z(theta, parts)
        return float(np.sum(z[slice(None) if rows is None else rows]**2))

    def fit(self, rows=None, parts=None, prior=None):
        f = (lambda t: self.chi2(t, rows, parts)) if prior is None else \
            (lambda t: 0.5*self.chi2(t, rows, parts)+0.5*((t-prior[0])/prior[1])**2)
        r = minimize_scalar(f, bounds=(-8, 8), method="bounded", options=dict(xatol=1e-7))
        t, h = float(r.x), 1e-3
        c2 = (self.chi2(t+h, rows, parts)-2*self.chi2(t, rows, parts)+self.chi2(t-h, rows, parts))/h**2
        return t, (np.sqrt(2/c2) if c2 > 0 else np.nan)


def averaged_pick_weights(sc, pb, sel, arm):
    rows = sel[(sel.ensemble == sc.ens) & (sel.arm == arm)].sort_values("split_idx")
    if rows.empty:
        raise SystemExit(f"no rule-D picks for {arm} / {sc.ens} in the selection run")
    ws = []
    for _, row in rows.iterrows():
        w = DIAG.pick_weights(sc, arm, row)
        ws.append(pb.p0 if w is None else np.asarray(w, float))
    return np.mean(ws, axis=0), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaign", type=Path, required=True, help="ABSOLUTE campaign path (run specs store it)")
    ap.add_argument("--run", type=Path, required=True, help="selection run directory (selection.csv)")
    ap.add_argument("--arm", default="kl_hierCsoft_p0_adam0.1_cal-pool-offset-frameuptake_xa2C")
    ap.add_argument("--peptides", default="60-74,68-75")
    ap.add_argument("--mix", default="0.5,0.5", help="ensemble masses in the pool, in R.ENSEMBLES order")
    ap.add_argument("--propka", type=Path, default=HERE/"_moprp_propka_20261122")
    ap.add_argument("--propka-error", type=float, default=1.0, help="PROPKA His pKa uncertainty (pKa units)")
    ap.add_argument("--out", type=Path, default=HERE/"_moprp_his_offset_20261122")
    ap.add_argument("--region", choices=("peptides", "expfact0"), default="peptides",
                    help="peptides: every amide the peptides cover (option a); expfact0: of those, only residues "
                         "with exPfact median ln PF == 0 (data/_MoPrP/median.pfact)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mix = dict(zip(R.ENSEMBLES, (float(x) for x in args.mix.split(","))))
    sel = pd.read_csv(args.run/"selection.csv")
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    peps = args.peptides.split(",")
    parts, picks, wmap = [], [], {}
    for ens in R.ENSEMBLES:
        sc = SEL.Scorer(args.campaign, ens)
        pb = DIAG.Problem(sc, args.arm)
        w, rows = averaged_pick_weights(sc, pb, sel, args.arm)
        parts.append((mix[ens], pb, w))
        wmap[ens] = (w, pb.p0)
        picks += [dict(ensemble=ens, fold=int(r.split_idx), S=r.S, kind=r.kind, step=int(r.step), ESS=r.ESS)
                  for _, r in rows.iterrows()]
        labels = sc.labels
    prow = [labels.index(p) for p in peps]
    region = np.flatnonzero(np.abs(parts[0][1].M[prow]).sum(0) > 0)
    resid = np.array([t["residues"][0] for t in json.loads((R.FEATURES_SRC/f"topology_{R.ENSEMBLES[0]}.json"
                                                             ).read_text())["topologies"]])
    if args.region == "expfact0":
        pfact = dict(np.loadtxt(R.DATA/"median.pfact"))
        region = np.array([j for j in region if pfact.get(int(resid[j]), np.nan) == 0.0])
    others = [j for j in range(len(labels)) if j not in prow and np.abs(parts[0][1].M[j, region]).sum() > 0]
    pool = Pooled(parts, prow, region)

    # ---- PROPKA
    pk = pd.read_csv(args.propka/"pka_frames.csv")
    pk = pk[(pk.group == "HIS") & (pk.resid == HIS)]
    st = pd.read_csv(args.propka/"stability_frames.csv")
    wp = np.concatenate([mix[e]*wmap[e][0] for e in R.ENSEMBLES])
    pka = np.concatenate([pk[pk.ensemble == e].sort_values("frame").pKa.to_numpy() for e in R.ENSEMBLES])
    pka_u = float(pk.model_pKa.iloc[0])
    if pka.size != wp.size:
        raise ValueError("PROPKA frames do not match the frame weights")
    th_mean = LN10*(pka_u-float(wp@pka))
    th_bind = LN10*(pka_u-np.log10(float(wp@10**pka)))
    th_sd = LN10*float(np.sqrt(wp@(pka-wp@pka)**2))
    sig_p = LN10*args.propka_error
    dG = {pH: np.concatenate([st[(st.ensemble == e) & (st.pH == pH)].sort_values("frame").dG_fold.to_numpy()
                              for e in R.ENSEMBLES]) for pH in (4.0, 7.0)}
    ddG = float(wp@(dG[4.0]-dG[7.0]))

    # ---- fits
    out = []

    def row(method, theta, s=np.nan, note=""):
        z = pool.z(theta)
        d = dict(method=method, theta=theta, theta_se=s, lnPF_change=-theta, chi2_total=float(np.sum(z**2)), note=note)
        for k, p in enumerate(peps):
            d[f"chi2_{p}"], d[f"mean_z_{p}"] = float(np.sum(z[k]**2)), float(z[k].mean())
        out.append(d)
    row("no offset", 0.0)
    t_free, s_free = pool.fit()
    row("free (both peptides)", t_free, s_free)
    for k, p in enumerate(peps):
        t, s = pool.fit(rows=[k])
        row(f"free ({p} alone)", t, s)
    for e, part in zip(R.ENSEMBLES, parts):
        t, s = pool.fit(parts=[(1.0, part[1], part[2])])
        row(f"free, {e} only", t, s, note="prediction from this ensemble alone; chi2 columns use the pool")
    row("PROPKA fixed (mean pKa)", th_mean, th_sd, note="theta_se = weighted SD over frames")
    row("PROPKA fixed (binding polynomial)", th_bind, sig_p, note=f"theta_se = sigma_P ({args.propka_error} pKa)")
    t_map, s_map = pool.fit(prior=(th_bind, sig_p))
    row("Gaussian prior (PROPKA binding)", t_map, s_map)
    res = pd.DataFrame(out)
    res.to_csv(args.out/"offsets.csv", index=False)
    pd.DataFrame(picks).to_csv(args.out/"picks.csv", index=False)
    summary = dict(arm=args.arm, run=str(args.run), mix=mix, peptides=peps,
                   region=args.region, region_residues=[int(r) for r in resid[region]], kept_peptides_touching_region=[labels[j] for j in others],
                   propka=dict(his=HIS, mouse=HIS+122, model_pKa=pka_u, pKa_mean=float(wp@pka),
                               pKa_binding=float(np.log10(wp@10**pka)), theta_mean=th_mean, theta_binding=th_bind,
                               theta_frame_sd=th_sd, sigma_P=sig_p, propka_error=args.propka_error),
                   tension=(t_free-th_bind)/np.sqrt(s_free**2+sig_p**2),
                   propka_whole_protein=dict(ddG_fold_pH4_minus_pH7_kcal=ddG, lnPF_change=-ddG/RT_KCAL,
                                             note="positive ddG = less stable at pH 4; cross-check for b0 only"))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200):
        print(res.drop(columns="note").round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("region_residues", "kept_peptides_touching_region", "propka",
                                              "tension", "propka_whole_protein")}, indent=1))
    figure(pool, res, peps, wmap, pk, args.out, t_free, th_bind, t_map, sig_p, args.arm)


def figure(pool, res, peps, wmap, pk, out, t_free, th_bind, t_map, sig_p, arm):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    tt = pool.T
    curves = (("no offset", 0.0, "#b4b2a9", "-"), (f"free θ = {t_free:+.2f}", t_free, "#0072B2", "-"),
              (f"PROPKA θ = {th_bind:+.2f}", th_bind, "#009E73", "--"),
              (f"Gaussian prior θ = {t_map:+.2f}", t_map, "#D55E00", ":"))
    for k, p in enumerate(peps):
        a = ax[0, k]
        a.errorbar(tt, pool.y[k], yerr=pool.sig[k], fmt="o", color="#2b2b2b", ms=4, capsize=2, label="data ± σ")
        for lab, th, col, ls in curves:
            a.plot(tt, pool.pred(th)[k], ls, color=col, lw=2, label=lab)
        a.set_xscale("log")
        a.set_title(f"{p} (mouse {int(p.split('-')[0])+122}-{int(p.split('-')[1])+122})", fontsize=10)
        a.set_xlabel("time (min)")
        a.set_ylabel("uptake (pooled prediction)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(frameon=False, fontsize=8)
    a = ax[1, 0]
    show = res[res.method != "no offset"].reset_index(drop=True)
    cols = ["#0072B2" if m.startswith("free") else "#009E73" if m.startswith("PROPKA") else "#D55E00"
            for m in show.method]
    a.errorbar(show.theta, range(len(show)), xerr=show.theta_se.fillna(0), fmt="none", ecolor="#8c8c8c", capsize=3)
    a.scatter(show.theta, range(len(show)), c=cols, s=45, zorder=3)
    a.set_yticks(range(len(show)), show.method, fontsize=8)
    a.invert_yaxis()
    a.axvline(0, color="#52514e", lw=0.8)
    a.set_xlabel(f"θ  (ln k offset on {len(pool.region)} residues;  ln PF change = −θ)")
    a.spines[["top", "right"]].set_visible(False)
    a = ax[1, 1]
    bins = np.linspace(3.4, 6.8, 35)
    for e, col in zip(R.ENSEMBLES, ("#0072B2", "#E69F00")):
        x = pk[pk.ensemble == e].sort_values("frame").pKa.to_numpy()
        w, p0 = wmap[e]
        a.hist(x, bins=bins, weights=w, histtype="step", lw=2, color=col, label=f"{e}, reweighted")
        a.hist(x, bins=bins, weights=p0, histtype="step", lw=1, ls="--", color=col, label=f"{e}, p0")
    a.axvline(float(pk.model_pKa.iloc[0]), color="#52514e", lw=0.8, ls=":", label="model pKa (unfolded)")
    a.set_xlabel(f"PROPKA pKa of His{HIS} (mouse His{HIS+122})")
    a.set_ylabel("weight")
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([], [], color=c, lw=lw, ls=ls, label=f"{e}, {k}")
                      for e, c in zip(R.ENSEMBLES, ("#0072B2", "#E69F00"))
                      for k, lw, ls in (("reweighted", 2, "-"), ("p0", 1, "--"))]
             + [Line2D([], [], color="#52514e", lw=0.8, ls=":", label="model pKa (unfolded)")],
             frameon=False, fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"His{HIS} offset for 60-74 / 68-75 from the reweighted pool (fold-averaged rule-D picks of\n{arm})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out/"his_offset.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
