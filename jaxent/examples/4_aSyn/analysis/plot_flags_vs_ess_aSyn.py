"""Fit quality vs ESS of the selected reweightings, per buffer target, one column per full-length MD ensemble
(Tris-MD 1.08 us, control-MD 1.08 us, Shaw-MD)  (2026-12-08).

Reads <run>/_selection/picks.csv and candidates.csv (select_asyn_residue_pf.py) of the SigmaMSE residue-PF fits and
plots, per buffer condition, mean +- SD over the 3 seqclu3 splits (per-split values as small points), x = ESS (%) of
the selected frame weights against one of
  flags   held-out Šidák flags      #|z| > t_n(n_val), alpha 0.05 (ho_n_flags)
  chi2    held-out chi^2            mean z^2 over the held-out residues (ho_chi2; reduced chi^2), log axis
  dflags  held-out flag change      flags(pick) - flags(uniform prior), same condition and split (the candidates.csv
                                    kind == "prior" row)
For ruleD_gci_ens the *_ens columns (with the ensemble term) are used, as that selector does. Flags are raw counts out
of n_val held-out residues (59, 61 or 64 depending on the split; n_val is in the CSV).

--residues LO HI (e.g. 20 80): instead of the held-out residues, score every residue in LO..HI with data in the
split files (train + val; the same set for every split), re-predicted here from the picks' selected weights
(_selection/_extracted/<rule>/) and the uniform prior with the run's stage-1 BV parameters and the run's features
(manifest --features-dir; select_asyn_residue_pf's default Tris-MD features when absent), with
select_asyn_residue_pf's forward pass, sigma (measured SD/k_obs floored at the condition median), ensemble term and
Sidak threshold (jaxent.src.analysis.gci_selection.heldout_scores). Writes to <campaign out>/fit_quality_res<LO>-<HI>
_vs_ess. Mean +- SD over the splits now reflects the split's pick only (the residue set is fixed).

The y ranges are fixed defaults (METRICS; separate defaults for the *_ens columns), identical across --bv-approach so
the pages can be compared; override with --ylim <metric> <lo> <hi>.

  python jaxent/examples/4_aSyn/analysis/plot_flags_vs_ess_aSyn.py [--bv-approach scale|offset|offset71]
      [--fit-root <fitting dir>] [--out <dir>] [--rules ruleD_gci ...] [--metrics flags chi2 dflags]
      [--ylim flags 30 60] [--residues 20 80]

--fit-root defaults to this checkout's fitting/; point it at the checkout that holds the runs of the chosen
campaign. Writes <out>/<metric>_vs_ess_<loss>_<rule>.png/.pdf and fit_quality_vs_ess_<loss>.csv (plotted values).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter  # noqa: E402

from compare_md_truncations_aSyn import (  # noqa: E402
    CAMPAIGN_NOTE, CAMPAIGN_OUT, CAMPAIGN_SETS, COND_COLOUR, CONDITIONS, FIT, HERE, RULES, SPLIT, TITLE_KEEP,
    selector_text)
from composite_tris_md_standard_aSyn import ENSEMBLES  # noqa: E402
from jaxent.examples.common.plotting.composite import (  # noqa: E402
    COMPOSITE_RC, SUPTITLE_FONTSIZE, column_title, display_name, wrap_title)

LOSS = "SigmaMSE"
SHAW_KEY = {"scale": "shaw", "offset": "shaw-offset", "offset71": "shaw-offset71"}
COLUMNS = (("Tris-MD", "Tris-MD (1.08 µs)"), ("control-MD", "control-MD (1.08 µs)"),
           ("Shaw-MD", "Shaw-MD (3 × 30 µs)"))   # PED00543-5 deposits (Borthakur et al. 2025): 30 µs per force field
# metric: (y label, log axis, default ylim, default ylim for the *_ens columns, page-title name); {scope} is
# "held-out" or "res LO–HI"
METRICS = {
    "flags": ("{scope} Šidák flags", False, (30, 60), (5, 50), "{Scope} Šidák flags"),
    "chi2": (r"{scope} $\chi^2$ (mean $z^2$)", True, (50, 1200), (5, 150), r"{Scope} $\chi^2$"),
    "dflags": ("{scope} flag change\n(pick − uniform prior)", False, (-10, 5), (-10, 5), "{Scope} flag change"),
}
# defaults for --residues 20 80 (60 residues with data in 20-80, every split)
METRICS_RANGE = {"flags": ((25, 60), (0, 45)), "chi2": ((30, 500), (2, 50)), "dflags": ((-20, 8), (-20, 8))}
X_LIM = (-3, 122)
TITLE_WRAP = 85     # page-title wrap width (chars) for the 10.8 in page; keeps the title inside the panel row   # ESS is <= 100 %; room for SD bars that run past it


def run_patterns(approach):
    """Full-length run-dir pattern per ensemble column for one campaign set."""
    campaigns, _ = CAMPAIGN_SETS[approach]
    runs = {md: pattern for md, length, pattern, _ in campaigns if length == 1.08}
    runs["Shaw-MD"] = ENSEMBLES[SHAW_KEY[approach]][0]
    return runs


def load(fit_root, approach, loss):
    rows = []
    for md, pattern in run_patterns(approach).items():
        sel = fit_root/pattern.format(loss=loss)/"_selection"
        p = pd.read_csv(sel/"picks.csv", dtype={"split": str})
        c = pd.read_csv(sel/"candidates.csv", dtype={"split": str})
        prior = c[c.kind == "prior"].set_index(["condition", "split"])
        if len(prior) != 3*len(CONDITIONS):
            raise ValueError(f"{sel}/candidates.csv: {len(prior)} prior rows, expected {3*len(CONDITIONS)}")
        for rule in RULES:
            sfx = "_ens" if rule == "ruleD_gci_ens" else ""
            g = p[p.rule == rule]
            if len(g) != 3*len(CONDITIONS):
                raise ValueError(f"{sel}/picks.csv: {len(g)} picks for {rule}, expected {3*len(CONDITIONS)}")
            p0 = prior.loc[list(zip(g.condition, g.split))]
            rows.append(pd.DataFrame(dict(
                md=md, rule=rule, condition=g.condition.values, split=g.split.values, S=g.S.values,
                ESS_pct=100*g.ESS.values, n_val=g.n_val.values,
                flags=g[f"ho_n_flags{sfx}"].values, chi2=g[f"ho_chi2{sfx}"].values,
                flags_prior=p0[f"ho_n_flags{sfx}"].values, chi2_prior=p0[f"ho_chi2{sfx}"].values)))
    t = pd.concat(rows, ignore_index=True)
    t["dflags"] = t["flags"] - t["flags_prior"]   # (t.flags is the pandas DataFrame.flags attribute)
    return t


def load_range(fit_root, approach, loss, lo, hi):
    """Scores of the picks and the uniform prior on every residue lo..hi with data (see the module docstring)."""
    import jaxent.src.interfaces.topology as pt
    import select_asyn_residue_pf as sel
    from jaxent.src.analysis.gci_selection import heldout_scores
    from jaxent.src.models.HDX.BV.features import BV_input_features

    sel.SPLIT_TYPE = SPLIT
    sigma = pd.read_csv(sel.DATA/"aSyn_PF_sigma.csv", index_col=0)
    n_eff = float(pd.read_csv(sel.NEFF_TABLE).query("method.str.startswith('replicate')", engine="python")
                  .N_eff.iloc[0])
    rows = []
    for md, pattern in run_patterns(approach).items():
        run = fit_root/pattern.format(loss=loss)
        opts = json.loads((run/"scale_campaign_manifest.json").read_text()).get("options", [])
        fdir = Path(opts[opts.index("--features-dir")+1]) if "--features-dir" in opts else sel.DATA/"tris_MD"/"features"
        fixed = json.loads((run.parent/f"{run.name}_stage1"/"fixed_bv_params.json").read_text())
        feat = BV_input_features.load(str(fdir/"features.npz"))
        H = np.asarray(feat.heavy_contacts, np.float64)
        A = np.asarray(feat.acceptor_contacts, np.float64)
        fres = [int(t.residues[0]) for t in pt.PTSerialiser.load_list_from_json(fdir/"topology.json")]
        ridx = {r: i for i, r in enumerate(fres)}
        u = np.full(H.shape[1], 1.0/H.shape[1])
        picks = pd.read_csv(run/"_selection"/"picks.csv", dtype={"split": str})
        print(f"{approach} {md}: {fdir}")
        for cond in CONDITIONS:
            sg = sigma[cond].dropna()
            floor = float(np.median(sg[sg > 0]))
            seg = sel.segments(cond)
            res_sets = []
            for split in sorted(picks[picks.condition == cond].split.unique()):
                r_tr, y_tr = sel.split_residues(cond, split, "train")
                r_va, y_va = sel.split_residues(cond, split, "val")
                r, y = np.r_[r_tr, r_va], np.r_[y_tr, y_va]
                keep = (r >= lo) & (r <= hi)
                order = np.argsort(r[keep])
                r, y = r[keep][order], y[keep][order]
                res_sets.append(tuple(r))
                idx = np.array([ridx[x] for x in r])
                sig = np.maximum(sigma.loc[r, cond].to_numpy(float), floor)
                if np.isnan(sig).any():
                    raise ValueError(f"{cond}: missing sigma for residues {r[np.isnan(sig)]}")
                fx = next(iter(fixed[cond].values()))[split]
                bc, bh, delta = float(fx["bv_bc"]), float(fx["bv_bh"]), float(fx.get("log_pf_offset", 0.0))
                var_frames = np.var(bc*H[idx] + bh*A[idx], axis=1, ddof=1)
                sig_ens = np.sqrt(sig**2 + var_frames/n_eff)
                grp = np.array([seg[x] for x in r])

                def scores(w, s):
                    return heldout_scores(y, sel.jaxent_lnpf(H, A, w, bc, bh, delta)[idx], s, w, groups=grp)
                prior = {False: scores(u, sig), True: scores(u, sig_ens)}
                for rule in RULES:
                    f = run/"_selection"/"_extracted"/rule/f"{cond}_{loss}_{SPLIT}_split{split}_selected.npz"
                    w = np.asarray(np.load(f)["frame_weights"][0], float)
                    w = w/w.sum()
                    ens = rule == "ruleD_gci_ens"
                    sc = scores(w, sig_ens if ens else sig)
                    pk = picks[(picks.rule == rule) & (picks.condition == cond) & (picks.split == split)]
                    if len(pk) != 1 or abs(pk.ESS.iloc[0] - sc["ESS"]) > 1e-4:
                        raise ValueError(f"{f}: ESS {sc['ESS']:.5f} does not match picks.csv ({pk.ESS.tolist()})")
                    rows.append(dict(md=md, rule=rule, condition=cond, split=split, S=pk.S.iloc[0],
                                     ESS_pct=100*sc["ESS"], n_res=sc["n_cells"], flags=sc["n_flags"],
                                     chi2=sc["ho_chi2"], flags_prior=prior[ens]["n_flags"],
                                     chi2_prior=prior[ens]["ho_chi2"]))
            if len(set(res_sets)) != 1:
                raise ValueError(f"{cond}: residue set {lo}-{hi} differs between splits")
    t = pd.DataFrame(rows)
    t["dflags"] = t["flags"] - t["flags_prior"]
    return t


def page(t, rule, metric, ylim, title, path, scope="held-out"):
    ylabel, log, _, _, _ = METRICS[metric]
    ylabel = ylabel.format(scope=scope)
    t = t[t.rule == rule]
    with plt.rc_context(COMPOSITE_RC):
        lines = wrap_title(title, TITLE_WRAP, keep=TITLE_KEEP)
        n_lines = len(lines)
        # fixed margins in inches so the axes size does not depend on the title length
        top_in = 0.14+0.24*n_lines+0.45                 # page title + column titles
        bot_in, left_in, right_in, ax_h = 1.05, 0.75, 0.1, 2.6
        H = top_in+ax_h+bot_in
        fig, axes = plt.subplots(1, len(COLUMNS), figsize=(3.6*len(COLUMNS), H), sharex=True, sharey=True)
        for ax, (md, col_title) in zip(axes, COLUMNS):
            g = t[t.md == md]
            if metric == "dflags":
                ax.axhline(0, color="0.3", lw=0.8, zorder=1)
            for cond in CONDITIONS:
                c = g[g.condition == cond]
                col = COND_COLOUR[cond]
                y = c[metric]
                ax.scatter(c.ESS_pct, y, s=12, color=col, alpha=0.35, lw=0, zorder=2)
                ax.errorbar(c.ESS_pct.mean(), y.mean(), xerr=c.ESS_pct.std(ddof=1), yerr=y.std(ddof=1),
                            fmt="o", ms=7, color=col, mec="white", mew=0.8, elinewidth=1.3, capsize=3, zorder=3,
                            label=display_name(cond))
            column_title(ax, col_title)
            ax.set_xlabel("ESS (%)")
            ax.grid(color="0.9", lw=0.5, zorder=0, which="major")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        suffix = " (with ensemble term)" if rule == "ruleD_gci_ens" and metric != "dflags" else ""
        axes[0].set_ylabel(ylabel + suffix)
        axes[0].set_xlim(*X_LIM)
        axes[0].set_xticks(range(0, 101, 20))
        if log:
            axes[0].set_yscale("log")
            axes[0].set_yticks([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if ylim[0] <= v <= ylim[1]])
            axes[0].yaxis.set_major_formatter(ScalarFormatter())
            axes[0].yaxis.set_minor_formatter(NullFormatter())
        else:
            axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0].set_ylim(*ylim)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(CONDITIONS), frameon=False,
                   bbox_to_anchor=(0.5, 0.02), handletextpad=0.3, columnspacing=1.6)
        fig.suptitle("\n".join(lines), fontsize=SUPTITLE_FONTSIZE, fontweight="normal", y=1-0.08/H, va="top")
        W = fig.get_figwidth()
        fig.subplots_adjust(left=left_in/W, right=1-right_in/W, bottom=bot_in/H, top=1-top_in/H, wspace=0.12)
        for ext in ("png", "pdf"):
            fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    lo, hi = t[metric].min(), t[metric].max()
    if lo < ylim[0] or hi > ylim[1]:
        print(f"WARNING {path.name}: data {lo:g}..{hi:g} outside ylim {ylim}")
    print(f"Saved {path.with_suffix('.png')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bv-approach", choices=sorted(CAMPAIGN_SETS), default="scale")
    ap.add_argument("--fit-root", type=Path, default=FIT)
    ap.add_argument("--out", type=Path, default=None, help="default: analysis/<campaign out>/fit_quality_vs_ess")
    ap.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES))
    ap.add_argument("--metrics", nargs="+", choices=sorted(METRICS), default=list(METRICS))
    ap.add_argument("--ylim", nargs=3, action="append", default=[], metavar=("METRIC", "LO", "HI"),
                    help="override a metric's y range (all selectors), e.g. --ylim chi2 40 1500")
    ap.add_argument("--residues", nargs=2, type=int, default=None, metavar=("LO", "HI"),
                    help="score all residues LO..HI instead of the held-out residues")
    args = ap.parse_args()
    ylim_override = {m: (float(lo), float(hi)) for m, lo, hi in args.ylim}
    if args.residues:
        lo, hi = args.residues
        sub, scope = f"fit_quality_res{lo}-{hi}_vs_ess", f"res {lo}–{hi}"
        t = load_range(args.fit_root, args.bv_approach, LOSS, lo, hi)
    else:
        sub, scope = "fit_quality_vs_ess", "held-out"
        t = load(args.fit_root, args.bv_approach, LOSS)
    out = args.out or HERE/CAMPAIGN_OUT[args.bv_approach]/sub
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out/f"fit_quality_vs_ess_{LOSS}.csv", index=False)
    note = CAMPAIGN_NOTE[args.bv_approach].lstrip("; ") or "scaled BV (res 20–80)"
    for metric in args.metrics:
        _, _, ylim, ylim_ens, name = METRICS[metric]
        if args.residues:
            ylim, ylim_ens = METRICS_RANGE[metric]
        name = name.format(Scope=f"Residue {args.residues[0]}–{args.residues[1]}" if args.residues else "Held-out")
        for rule in args.rules:
            yl = ylim_override.get(metric, ylim_ens if rule == "ruleD_gci_ens" else ylim)
            page(t, rule, metric, yl,
                 f"{name} vs ESS by buffer — {selector_text(rule, LOSS)}; N-tip 2–9 masked, {note}; "
                 f"mean ± SD over 3 splits",
                 out/f"{metric}_vs_ess_{LOSS}_{rule}", scope=scope)


if __name__ == "__main__":
    main()
