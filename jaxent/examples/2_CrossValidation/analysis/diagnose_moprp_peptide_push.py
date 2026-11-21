#!/usr/bin/env python3
"""Which peptides pull the MoPrP reweighting towards more-open frames?  (2026-11-20)

The hierarchical-p0 fits (free: kl_<v>_p0_adam0.1, fixed shells: kl_<v>fix_p0_adam0.1; frame-uptake + offset,
ensemble prior) move weight from p0 towards frames the cluster rules call more open, even when the level masses are
held fixed.  This script attributes that move to individual peptides, for every rule-D pick (pool 'final', the
same picks as plot_moprp_p0_effect.py), per ensemble x p0 variant x regime x fold:

1. residuals at p0 and at the pick, z = (y - D w)/sigma_p (D = per-frame peptide uptake, frame-uptake averaging
   with the arm's calibrated k_int and BV parameters; checked against Scorer.pred_general and the saved losses);
2. pull_j = sum_t z0_jt (D_jt . d)/sigma_j with d = w_pick - p0: minus half the initial slope of peptide j's chi2
   along the move the fit actually made (> 0: peptide j's fit improves along the move).  Exact split of the
   data-term slope; reported for training folds (drives the fit) and held-out folds (agrees with it or not);
   pull_open_j: the same along a generic Folded -> PUF1 transfer of p0 mass (per 1 % of mass), fit-independent;
3. leave-one-peptide-out (LOPO): NumPy L-BFGS refits of the pipeline objective  S_p*sigma_loss_train + KL(w||p0)
   (free: softmax; fixed: within-shell softmax at the p0 shell masses) on the fold's training peptides with and
   without each peptide, at the pick's S_p.  The all-peptide refit is compared with the pipeline pick.
   Effect of dropping j: fraction of the reweighting removed, 1 - KL(w_-j||p0)/KL(w_all||p0), and the change in
   cluster populations;
4. rate-offset check at p0: the single ln k shift s_j that best fits each peptide alone (a BV/k_int bias moves all
   of a peptide's rates together), with its chi2 before / after.

Peptide types (mouse = seq + 122) follow data/build_moprp_p0_hierarchy.py (Moulick et al. 2015 assignment):
PUF1-type {127-132, 133-148, 197-204, 197-206, 217-223}, PUF2-type {149-153, 154-167, 155-162}, global {205-212}.

  python jaxent/examples/2_CrossValidation/analysis/diagnose_moprp_peptide_push.py \
      --campaign jaxent/examples/2_CrossValidation/fitting/jaxENT/_moprp_bv_prior_20261116
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import select_moprp_recipe_sidecars as SEL  # noqa: E402

R = SEL.R
CAL = "cal-ens-offset-frameuptake"
VARIANTS = ("hierC", "hierB", "hierQ70")
REGIMES = {"free": "kl_{v}_p0_adam0.1_" + CAL, "fixed": "kl_{v}fix_p0_adam0.1_" + CAL}
OFF = 122
TYPES = {"PUF1-type": ("127-132", "133-148", "197-204", "197-206", "217-223"),
         "PUF2-type": ("149-153", "154-167", "155-162"), "global": ("205-212",)}
TYPE_COLOUR = {"PUF1-type": "#0072B2", "PUF2-type": "#E69F00", "global": "#CC79A7", "untyped": "#8c8c8c"}
REGIME_MARK = {"free": "o", "fixed": "s"}
EPS_SHIFT = 1e-3     # skip "fraction removed" when the full refit moved less than this (KL nats)


def peptide_types(labels):
    out = []
    for lab in labels:
        s, e = (int(x) for x in lab.split("-"))
        mouse = f"{s+OFF}-{e+OFF}"
        out.append((mouse, next((t for t, segs in TYPES.items() if mouse in segs), "untyped")))
    return out


class Problem:
    """Per-frame peptide uptake D (n_pep, n_t, F) of one arm, the data, and the pipeline training objective."""

    def __init__(self, sc, arm):
        spec = R.build_specs(sc.campaign, ensembles=(sc.ens,), arms=(arm,), splits=(0,))[0]
        k, bc, bh = SEL.arm_inputs(spec)
        Kr = k[:, None]*np.exp(-(bc*sc.h+bh*sc.a))
        U = 1-np.exp(-Kr[:, :, None]*sc.T[None, None, :])            # (res, F, t)
        self.D = np.einsum("jr,rft->jtf", sc.M, U)
        self.Kr, self.bc, self.bh, self.k = Kr, bc, bh, k
        self.y, self.sig, self.T, self.M = sc.y, sc.sig_pep, sc.T, sc.M
        self.logp0 = sc.logp0_for(arm)
        self.p0 = np.exp(self.logp0-logsumexp(self.logp0))
        st = R.arm_settings(arm)
        self.fixed = st["fixed_shells"]
        self.ids = self.masses = None
        if self.fixed:
            sh = R.p0_shells(np.load(spec.lagrangian_path)["indicators"], self.logp0)
            self.ids, self.masses = sh["ids"], sh["masses"]
        self.O = np.atleast_2d(np.load(spec.lagrangian_path)["indicators"]).astype(float)
        for w in (self.p0, np.full(len(self.p0), 1/len(self.p0))):
            gap = np.abs(self.pred(w)-sc.pred_general(w, bc, bh, "frame_uptake", k=k)).max()
            if gap > 1e-9:
                raise ValueError(f"{arm}: uptake tensor disagrees with Scorer.pred_general by {gap}")

    def pred(self, w):
        return self.D@w

    def z(self, w):
        return (self.y-self.pred(w))/self.sig[:, None]

    def sigma_loss(self, w, rows):
        prec = 1/self.sig[rows]**2
        W = prec*len(rows)/prec.sum()
        r = self.pred(w)[rows]-self.y[rows]
        return float(0.5*np.sum(W[:, None]*r**2)/r.size)

    def _w(self, eta):
        if not self.fixed:
            return np.exp(eta-logsumexp(eta))
        n = len(self.masses)
        mx = np.array([eta[self.ids == g].max() for g in range(n)])
        e = np.exp(eta-mx[self.ids])
        return e/np.bincount(self.ids, e, n)[self.ids]*self.masses[self.ids]

    def refit(self, rows, S_p, eta0=None):
        """argmin S_p*sigma_loss(rows) + KL(w||p0) (the pipeline objective up to a positive factor)."""
        prec = 1/self.sig[rows]**2
        W = (prec*len(rows)/prec.sum())[:, None]
        Dr, yr = self.D[rows], self.y[rows]
        N = yr.size

        def f(eta):
            w = self._w(eta)
            r = Dr@w-yr
            lw = np.log(np.maximum(w, 1e-300))
            val = S_p*0.5*np.sum(W*r**2)/N+np.sum(w*(lw-self.logp0))
            G = S_p*np.einsum("jt,jtf->f", W*r, Dr)/N+lw-self.logp0
            if self.fixed:
                wg = np.bincount(self.ids, w*G, len(self.masses))/self.masses
                return val, w*(G-wg[self.ids])
            return val, w*(G-w@G)
        x0 = self.logp0.copy() if eta0 is None else eta0
        res = minimize(f, x0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-11, maxcor=30))
        return self._w(res.x), res

    def kl(self, w):
        nz = w > 0
        return float(np.sum(w[nz]*(np.log(w[nz])-self.logp0[nz])))

    def offset_fit(self, w, j):
        """Best single ln k shift s for peptide j alone (prediction with weights w): (s, chi2(0), chi2(s), z(s))."""
        res = np.flatnonzero(self.M[j])
        Kr = self.Kr[res]

        def z(s):
            U = 1-np.einsum("rft,f->rt", np.exp(-np.exp(s)*Kr[:, :, None]*self.T[None, None, :]), w)
            return (self.y[j]-self.M[j, res]@U)/self.sig[j]
        r = minimize_scalar(lambda s: float(np.sum(z(s)**2)), bounds=(-4, 4), method="bounded",
                            options=dict(xatol=1e-6))
        return float(r.x), float(np.sum(z(0.0)**2)), float(r.fun), z(float(r.x))


def pick_weights(sc, arm, row):
    if row.kind == "prior":
        return None
    from jaxent.src.utils.hdf import load_optimization_history_from_file
    spec = [s for s in R.build_specs(sc.campaign, ensembles=(sc.ens,), arms=(arm,), splits=(int(row.split_idx),))
            if s.s_index == int(row.s_index)][0]
    if spec.run_id != row.run_id:
        raise ValueError(f"run id mismatch {spec.run_id} != {row.run_id}")
    hist = load_optimization_history_from_file(str(spec.history_path))
    for kind, _thr, state, w in SEL.history_candidates(hist):
        if kind == row.kind and int(state.step) == int(row.step):
            return w
    raise ValueError(f"{row.run_id}: no {row.kind} state at step {row.step}")


def pops(sc, w):
    return {sc.state_mapping.get(i, i): float(w[sc.assign == i].sum()) for i in range(6)}


def analyse(args):
    sel = pd.concat([pd.read_csv(d/"selection.csv") for d in (args.free_run, args.fixed_run)], ignore_index=True)
    sel = sel[(sel["pool"] == "final") & (sel.rule == "D")]
    pep_rows, lopo_rows, check_rows, offset_rows, Z = [], [], [], [], {}
    for ens in R.ENSEMBLES:
        sc = SEL.Scorer(args.campaign, ens)
        types = peptide_types(sc.labels)
        n_pep = len(sc.labels)
        for v in VARIANTS:
            for regime, tmpl in REGIMES.items():
                arm = tmpl.format(v=v)
                t0 = time.time()
                pb = Problem(sc, arm)
                z0 = pb.z(pb.p0)
                if regime == "free":       # fit-independent checks, once per (ensemble, variant)
                    Z[f"{ens}|{v}|p0"] = z0
                    Z[f"{ens}|{v}|shift"] = np.zeros_like(z0)
                    for j in range(n_pep):
                        s, c0, c1, Z[f"{ens}|{v}|shift"][j] = pb.offset_fit(pb.p0, j)
                        offset_rows.append(dict(ensemble=ens, variant=v, peptide=sc.labels[j], mouse=types[j][0],
                                                type=types[j][1], ln_k_shift=s, chi2_p0=c0, chi2_shifted=c1,
                                                mean_z_p0=float(z0[j].mean())))
                cl = sc.assign
                puf1 = {k for k, n in sc.state_mapping.items() if n == "PUF1"}
                fold_ = {k for k, n in sc.state_mapping.items() if n == "Folded"}
                m1, mf = np.isin(cl, list(puf1)), np.isin(cl, list(fold_))
                d_open = 0.01*(np.where(m1, pb.p0, 0)/pb.p0[m1].sum()-np.where(mf, pb.p0, 0)/pb.p0[mf].sum())
                for k, (split, held, tr, va) in enumerate(sc.folds):
                    row = sel[(sel.ensemble == ens) & (sel.arm == arm) & (sel.split_idx == k)]
                    if len(row) != 1:
                        raise ValueError(f"{ens} {arm} fold {k}: {len(row)} rule-D picks")
                    row = row.iloc[0]
                    w = pick_weights(sc, arm, row)
                    w = pb.p0 if w is None else w
                    S_p = float(row.maxent_scaling) if row.kind != "prior" else np.nan
                    z1 = pb.z(w)
                    Z[f"{ens}|{v}|{regime}|{k}"] = z1
                    ho = float(np.mean(z1[va]**2))
                    replay = pb.sigma_loss(w, tr)
                    chk = dict(ensemble=ens, variant=v, regime=regime, fold=k, kind=row.kind, S=row.S,
                               ho_chi2_sel=row.ho_chi2, ho_chi2_here=ho, train_loss_sel=row.loss_train_replay,
                               train_loss_here=replay, KL_pick=pb.kl(w))
                    d = w-pb.p0
                    Dd, Do = pb.D@d, pb.D@d_open
                    for j in range(n_pep):
                        pep_rows.append(dict(
                            ensemble=ens, variant=v, regime=regime, fold=k, split=split, heldout=held,
                            peptide=sc.labels[j], mouse=types[j][0], type=types[j][1],
                            role="train" if j in tr else "heldout",
                            chi2_p0=float(np.sum(z0[j]**2)), chi2_pick=float(np.sum(z1[j]**2)),
                            mean_z_p0=float(z0[j].mean()), mean_z_pick=float(z1[j].mean()),
                            pull=float(np.sum(z0[j]*Dd[j])/pb.sig[j]),
                            pull_open=float(np.sum(z0[j]*Do[j])/pb.sig[j])))
                    if row.kind == "prior" or args.skip_lopo:
                        check_rows.append(chk)
                        continue
                    w_all, r_all = pb.refit(tr, S_p)
                    kl_all = pb.kl(w_all)
                    p_all = pops(sc, w_all)
                    chk.update(refit_success=bool(r_all.success), KL_refit=kl_all,
                               KL_pick_vs_refit=float(np.sum(w*(np.log(np.maximum(w, 1e-300))
                                                                -np.log(np.maximum(w_all, 1e-300))))),
                               max_dpop_pick_vs_refit=max(abs(p_all[s]-x) for s, x in pops(sc, w).items()),
                               obj_pick=S_p*replay+pb.kl(w), obj_refit=S_p*pb.sigma_loss(w_all, tr)+kl_all)
                    check_rows.append(chk)
                    for j in tr:
                        rows_j = [i for i in tr if i != j]
                        w_j, r_j = pb.refit(rows_j, S_p)
                        kl_j = pb.kl(w_j)
                        p_j = pops(sc, w_j)
                        lopo_rows.append(dict(
                            ensemble=ens, variant=v, regime=regime, fold=k, peptide=sc.labels[j], mouse=types[j][0],
                            type=types[j][1], S_p=S_p, success=bool(r_j.success), KL_all=kl_all, KL_drop=kl_j,
                            frac_removed=(1-kl_j/kl_all) if kl_all > EPS_SHIFT else np.nan,
                            **{f"dpop_{s}": 100*(p_j[s]-p_all[s]) for s in p_all},
                            **{f"pop_all_{s}": 100*p_all[s] for s in p_all},
                            **{f"dlevel{i+1}": 100*float(pb.O[i]@(w_j-w_all)) for i in range(pb.O.shape[0])}))
                print(f"[{ens}] {arm}: {time.time()-t0:.0f}s", flush=True)
    return (pd.DataFrame(pep_rows), pd.DataFrame(lopo_rows), pd.DataFrame(check_rows), pd.DataFrame(offset_rows),
            dict(Z, times_min=sc.T, labels=np.array(sc.labels)))


# ------------------------------------------------------------------------------------------------ figures
def ylabels(labels_types):
    return [f"{p}  ({m})" for p, m, _ in labels_types]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#52514e", lw=0.8)


def order(pep):
    o = pep.drop_duplicates("peptide")[["peptide", "mouse", "type"]]
    o = o.assign(start=o.peptide.str.split("-").str[0].astype(int), end=o.peptide.str.split("-").str[1].astype(int))
    o = o.sort_values(["start", "end"])
    return list(zip(o.peptide, o.mouse, o.type))


def type_legend(ax):
    h = [Line2D([], [], ls="", marker="o", color=c, label=t) for t, c in TYPE_COLOUR.items()]
    h += [Line2D([], [], ls="", marker=REGIME_MARK[r], mfc="white", mec="#52514e", label=f"{r} fit")
          for r in REGIME_MARK]
    ax.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=9)


def fig_pull(pep, out, column, xlabel, title, fname, roles=("train", "heldout")):
    lt = order(pep)
    ypos = {p: i for i, (p, _, _) in enumerate(lt)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True)
    for r, ens in enumerate(R.ENSEMBLES):
        for c, v in enumerate(VARIANTS):
            ax = axes[r, c]
            g = pep[(pep.ensemble == ens) & (pep.variant == v)]
            for dy, regime in ((-0.17, "free"), (0.17, "fixed")):
                for role in roles:
                    m = g[(g.regime == regime) & (g.role == role)].groupby(["peptide", "type"])[column].mean()
                    for (p, t), x in m.items():
                        ax.plot(x, ypos[p]+dy, REGIME_MARK[regime], ms=7, mec=TYPE_COLOUR[t],
                                mfc=TYPE_COLOUR[t] if role == "train" else "white", mew=1.5)
            style(ax)
            ax.set_title(f"{ens} · {v}", fontsize=11)
    axes[0, 0].set_yticks(range(len(lt)), ylabels(lt))
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        for tick, (_, _, t) in zip(ax.get_yticklabels(), lt):
            tick.set_color(TYPE_COLOUR[t] if t != "untyped" else "#3d3d3a")
    fig.suptitle(title, fontsize=12)
    fig.supxlabel(xlabel, y=0.05, fontsize=10)
    type_legend(fig.add_axes([0.1, 0.0, 0.8, 0.04], frameon=False, xticks=[], yticks=[]))
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out/fname, dpi=150)
    plt.close(fig)


def fig_lopo(lopo, pep, out):
    lt = order(pep)
    ypos = {p: i for i, (p, _, _) in enumerate(lt)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True, sharex=True)
    for r, ens in enumerate(R.ENSEMBLES):
        for c, v in enumerate(VARIANTS):
            ax = axes[r, c]
            g = lopo[(lopo.ensemble == ens) & (lopo.variant == v)]
            for dy, regime in ((-0.17, "free"), (0.17, "fixed")):
                m = g[g.regime == regime].groupby(["peptide", "type"])["frac_removed"].agg(["mean", "min", "max"])
                for (p, t), s in m.iterrows():
                    ax.plot([s["min"]*100, s["max"]*100], [ypos[p]+dy]*2, color=TYPE_COLOUR[t], lw=1, alpha=0.6)
                    ax.plot(s["mean"]*100, ypos[p]+dy, REGIME_MARK[regime], ms=7, color=TYPE_COLOUR[t])
            style(ax)
            ax.set_title(f"{ens} · {v}", fontsize=11)
    axes[0, 0].set_yticks(range(len(lt)), ylabels(lt))
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        for tick, (_, _, t) in zip(ax.get_yticklabels(), lt):
            tick.set_color(TYPE_COLOUR[t] if t != "untyped" else "#3d3d3a")
    fig.suptitle("Leave-one-peptide-out refits at each fold's picked S: how much of the move away from p0 "
                 "depends on each training peptide", fontsize=12)
    fig.supxlabel("reweighting removed when the peptide is dropped  (% of KL(w‖p0); mean and range over training "
                  "folds; < 0: the peptide holds the move back)", y=0.05, fontsize=10)
    type_legend(fig.add_axes([0.1, 0.0, 0.8, 0.04], frameon=False, xticks=[], yticks=[]))
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out/"peptide_lopo.png", dpi=150)
    plt.close(fig)


def fig_residuals(Z, offs, pep, out, ens, variant="hierC"):
    """z(t) per peptide: p0, the free / fixed picks (mean over folds), and p0 with the peptide's best ln k shift."""
    lt = order(pep)
    labels = list(Z["labels"])
    t = Z["times_min"]
    fig, axes = plt.subplots(2, 7, figsize=(17, 6.4), sharex=True, sharey=True)
    p0, sh = Z[f"{ens}|{variant}|p0"], Z[f"{ens}|{variant}|shift"]
    picks = {r: np.mean([Z[f"{ens}|{variant}|{r}|{k}"] for k in range(6)], axis=0) for r in REGIMES}
    for ax, (p, m, ty) in zip(axes.flat, lt):
        j = labels.index(p)
        o = offs[(offs.ensemble == ens) & (offs.variant == variant) & (offs.peptide == p)].iloc[0]
        ax.axhspan(-2, 2, color="#f0efeb", lw=0)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.plot(t, p0[j], color="#52514e", lw=2, label="p0")
        ax.plot(t, picks["free"][j], color="#0072B2", lw=1.5, label="free pick (fold mean)")
        ax.plot(t, picks["fixed"][j], color="#E69F00", lw=1.5, ls=(0, (4, 2)), label="fixed-shell pick (fold mean)")
        ax.plot(t, sh[j], color="#CC79A7", lw=1.5, ls=":", label="p0, peptide's k shifted by its best ln k")
        ax.set_xscale("log")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{p}  ({m})", fontsize=9, color=TYPE_COLOUR[ty] if ty != "untyped" else "#3d3d3a")
        ax.text(0.97, 0.95, f"ln k {o.ln_k_shift:+.1f}\nχ² {o.chi2_p0:.0f} → {o.chi2_shifted:.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#3d3d3a")
    for ax in axes[:, 0]:
        ax.set_ylabel("z = (measured − predicted)/σ\n(+: model too protected)")
    for ax in axes[1]:
        ax.set_xlabel("time (min)")
    axes[0, 0].legend(loc="lower left", fontsize=7, frameon=False)
    fig.suptitle(f"{ens} · {variant}: per-peptide residuals over time (band ±2).  Text: best single ln k shift for "
                 "that peptide alone at p0, and its χ² over 15 timepoints before → after", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out/f"peptide_residuals_{variant}_{ens}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--free-run", type=Path, default=HERE/"_moprp_p0_hierarchy_20261118")
    ap.add_argument("--fixed-run", type=Path, default=HERE/"_moprp_p0_fixed_20261119")
    ap.add_argument("--output-dir", type=Path, default=HERE/"_moprp_peptide_push_20261120")
    ap.add_argument("--skip-lopo", action="store_true")
    ap.add_argument("--plots-only", action="store_true", help="re-draw from the saved CSVs")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        pep, lopo, chk, offs = (pd.read_csv(out/f"{n}.csv") for n in ("peptides", "lopo", "checks", "offsets"))
        Z = dict(np.load(out/"residuals.npz"))
    else:
        pep, lopo, chk, offs, Z = analyse(args)
        frames = [(pep, "peptides"), (chk, "checks"), (offs, "offsets")]
        if args.skip_lopo and (out/"lopo.csv").exists():
            lopo = pd.read_csv(out/"lopo.csv")        # keep the previous LOPO refits
            chk_old = pd.read_csv(out/"checks.csv")
            chk = chk.merge(chk_old[[c for c in chk_old if c not in chk or c in ("ensemble", "variant", "regime", "fold")]],
                            on=["ensemble", "variant", "regime", "fold"], how="left")
            frames[1] = (chk, "checks")
        else:
            frames.append((lopo, "lopo"))
        for df, n in frames:
            df.to_csv(out/f"{n}.csv", index=False)
        np.savez_compressed(out/"residuals.npz", **Z)
    fig_pull(pep, out, "pull", "pull along the fit's move  (Σ_t z0·Δpred/σ; > 0: the peptide's fit improves)",
             "Per-peptide pull along the move each rule-D pick made from p0 (fold means; filled: training "
             "folds, hollow: held-out folds)", "peptide_pull.png")
    fig_pull(pep, out, "pull_open", "pull towards PUF1 per 1 % of p0 mass moved Folded → PUF1  (> 0: wants PUF1)",
             "Fit-independent: each peptide's preference at p0 for moving mass from Folded to PUF1 cluster frames",
             "peptide_pull_open.png", roles=("train",))
    for ens in R.ENSEMBLES:
        for v in ("hierC", "hierQ70"):
            fig_residuals(Z, offs, pep, out, ens, v)
    if len(lopo):
        fig_lopo(lopo, pep, out)
    meta = dict(script=Path(__file__).name, campaign=str(args.campaign), free_run=str(args.free_run),
                fixed_run=str(args.fixed_run), created=time.strftime("%Y-%m-%d %H:%M"))
    (out/"meta.json").write_text(json.dumps(meta, indent=2))
    print(chk.to_string(max_cols=30))


if __name__ == "__main__":
    main()
