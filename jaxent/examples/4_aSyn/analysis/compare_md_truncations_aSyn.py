"""Tris-MD vs control-MD at several trajectory lengths: coarse shape-state populations of the selected reweightings.

For every campaign (MD ensemble x trajectory length x fit loss; residue-PF scaled-BV setup, seqclu3 splits) and every
selector, loads the selected frame weights per (buffer condition, split) from <run>/_selection/_extracted/<rule>/ and
the matching coarse shape-state labels (Compact / Rod / Wavy, data/_cluster_inertia*/coarse_cluster_labels.npy).

  population  p_s = sum of weights of frames in state s (unweighted = the MD prior)
  ddF         ddF_s = -ln(p_s(condition) / p_s(Tris_only buffer))   [kT], per split, then mean +/- SD over splits

Writes <out>/coarse_states_per_split.csv, coarse_states_summary.csv and, per fit loss,
coarse_populations_<loss>.png and coarse_ddF_vs_buffer_<loss>.png.
"Tris_only" is the experimental buffer condition; "Tris-MD" / "control-MD" are the simulated ensembles.

  python jaxent/examples/4_aSyn/analysis/compare_md_truncations_aSyn.py [--out <dir>] [--bv-approach scale|offset|offset71]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EX = HERE.parent
FIT = EX / "fitting"
DATA = EX / "data"
SPLIT = "seqclu3_strat_segment_noNtip"
CONDITIONS = ("Tris_only", "Extracellular", "Intracellular", "Lysosomal")
RULES = ("ruleD_gci", "ruleD_gci_ens", "val_sigma_mse_min", "val_mse_min")
# manuscript names of the selectors and fit losses for page titles. SigmaMSE is the manuscript fit loss and is not
# named in titles; the seqclu3 split scheme is the same in every fit and is not named either.
RULE_LABEL = {"ruleD_gci": "GCI", "ruleD_gci_ens": "GCI-ens",
              "val_sigma_mse_min": r"min validation $\mathcal{L}_{\Sigma\mathrm{MSE}}$",
              "val_mse_min": r"min validation $\mathcal{L}_{\mathrm{MSE}}$"}
LOSS_LABEL = {"SigmaMSE": r"$\mathcal{L}_{\Sigma\mathrm{MSE}}$", "MSE": r"$\mathcal{L}_{\mathrm{MSE}}$"}
# phrases that page-title wrapping keeps on one line (composite.wrap_title keep=)
TITLE_KEEP = ("res 19–21 + 71–76", "res 71–76", "res 20–80", "N-tip 2–9 masked", "scaled BV", "fixed ln PF offset",
              "mean ± SD over 3 splits", "reverse KL", "2000 steps")


def selector_text(rule, loss="SigmaMSE"):
    """'selector GCI' (+ ', fit loss L_MSE' when the loss is not the manuscript SigmaMSE)."""
    return f"selector {RULE_LABEL[rule]}" + ("" if loss == "SigmaMSE" else f", fit loss {LOSS_LABEL[loss]}")
STATES = ("Compact", "Rod", "Wavy")
# coarse-state colours = the starting-structure colours (Rod (AF) red, Hairpin -> Wavy blue, Compact green;
#  plot_feature_distributions_aSyn_conditions.REF_COLORS)
STATE_COLOURS = {"Compact": "#2ca02c", "Rod": "#d62728", "Wavy": "#1f77b4"}
LOSSES = ("SigmaMSE", "MSE")
# (MD ensemble, aggregate MD time in us over the 9 replicates (truncate_trajectories.sh: proportional prefix of each
#  replicate; the full set is 1.08 us), run-dir pattern with {loss}, coarse-label dir)
CAMPAIGNS = (
    ("Tris-MD", 0.25, "_resPF_seqclu3_tris0.25us_{loss}_2000_20261114", "_cluster_inertia_tris_0.25us"),
    ("Tris-MD", 0.5, "_resPF_seqclu3_tris0.5us_{loss}_2000_20261114", "_cluster_inertia_tris_0.5us"),
    ("Tris-MD", 1.08, "_resPF_seqclu3_{loss}_2000_20261113", "_cluster_inertia"),
    ("control-MD", 0.25, "_resPF_seqclu3_control0.25us_{loss}_2000_20261114", "_cluster_inertia_control_0.25us"),
    ("control-MD", 0.5, "_resPF_seqclu3_control0.5us_{loss}_2000_20261114", "_cluster_inertia_control_0.5us"),
    ("control-MD", 1.08, "_resPF_seqclu3_control1.0us_{loss}_2000_20261114", "_cluster_inertia_control"),
)
# Fixed ln PF offset campaigns (2026-12-07): BV (0.35, 2.0) + delta, matched median on residues 19-21 + 71-76, no clamp;
# SigmaMSE only (fitting/campaign_records/_campaign_offset_20261207.sh).
OFFSET_CAMPAIGNS = (
    ("Tris-MD", 0.25, "_resPF_offset_seqclu3_tris0.25us_{loss}_2000_20261207", "_cluster_inertia_tris_0.25us"),
    ("Tris-MD", 0.5, "_resPF_offset_seqclu3_tris0.5us_{loss}_2000_20261207", "_cluster_inertia_tris_0.5us"),
    ("Tris-MD", 1.08, "_resPF_offset_seqclu3_tris1.0us_{loss}_2000_20261207", "_cluster_inertia"),
    ("control-MD", 0.25, "_resPF_offset_seqclu3_control0.25us_{loss}_2000_20261207", "_cluster_inertia_control_0.25us"),
    ("control-MD", 0.5, "_resPF_offset_seqclu3_control0.5us_{loss}_2000_20261207", "_cluster_inertia_control_0.5us"),
    ("control-MD", 1.08, "_resPF_offset_seqclu3_control1.0us_{loss}_2000_20261207", "_cluster_inertia_control"),
)
# Same, with the offset matched on residues 71-76 only (2026-12-08, fitting/campaign_records/_campaign_offset71_20261208.sh).
OFFSET71_CAMPAIGNS = tuple((md, length, pattern.replace("_resPF_offset_", "_resPF_offset71_").replace("20261207", "20261208"),
                            cdir) for md, length, pattern, cdir in OFFSET_CAMPAIGNS)
CAMPAIGN_SETS = {"scale": (CAMPAIGNS, LOSSES), "offset": (OFFSET_CAMPAIGNS, ("SigmaMSE",)),
                 "offset71": (OFFSET71_CAMPAIGNS, ("SigmaMSE",))}
# default output directory and page-title note per campaign set
CAMPAIGN_OUT = {"scale": "_md_truncations_20261114", "offset": "_md_truncations_offset_20261207",
                "offset71": "_md_truncations_offset71_20261208"}
CAMPAIGN_NOTE = {"scale": "", "offset": "; fixed ln PF offset (matched median, res 19–21 + 71–76)",
                 "offset71": "; fixed ln PF offset (matched median, res 71–76)"}
# buffer-condition colours, kept clear of the state colours (STATE_COLOURS: red / blue / green): Tris-only dark grey,
# Extracellular / Intracellular a light / deep purple pair, Lysosomal gold
COND_COLOUR = {"Tris_only": "0.25", "Extracellular": "#a083c9", "Intracellular": "#54278f", "Lysosomal": "#d9a000"}
MD_STYLE = {"Tris-MD": dict(ls="-", marker="o"), "control-MD": dict(ls="--", marker="s")}


def collect(campaigns=CAMPAIGNS, losses=LOSSES):
    rows = []
    for md, length, pattern, cdir in campaigns:
        labels = np.load(DATA / cdir / "coarse_cluster_labels.npy", allow_pickle=True)
        M = np.stack([labels == s for s in STATES]).astype(float)
        prior = M.mean(1)
        for loss in losses:
            ext = FIT / pattern.format(loss=loss) / "_selection" / "_extracted"
            if not ext.exists():
                print(f"missing: {ext}")
                continue
            for rule in RULES:
                for k in range(3):
                    for cond in CONDITIONS:
                        f = ext / rule / f"{cond}_{loss}_{SPLIT}_split{k:03d}_selected.npz"
                        if not f.exists():
                            continue
                        w = np.asarray(np.load(f)["frame_weights"][0], float)
                        if len(w) != len(labels):
                            raise ValueError(f"{f}: {len(w)} weights vs {len(labels)} labels ({cdir})")
                        p = M @ (w / w.sum())
                        rows.append(dict(md=md, length_us=length, loss=loss, rule=rule, split=k, condition=cond,
                                         ESS=float(1.0 / np.sum((w / w.sum()) ** 2) / len(w)),
                                         **{f"p_{s}": p[i] for i, s in enumerate(STATES)},
                                         **{f"prior_{s}": prior[i] for i, s in enumerate(STATES)}))
    t = pd.DataFrame(rows)
    ref = t[t.condition == "Tris_only"].set_index(["md", "length_us", "loss", "rule", "split"])
    for s in STATES:
        r = ref[f"p_{s}"].reindex(pd.MultiIndex.from_frame(t[["md", "length_us", "loss", "rule", "split"]])).to_numpy()
        t[f"ddF_{s}"] = -np.log(t[f"p_{s}"].to_numpy() / r)
    return t


def summarise(t):
    keys = ["md", "length_us", "loss", "rule", "condition"]
    cols = [c for c in t.columns if c.startswith(("p_", "ddF_", "prior_")) or c == "ESS"]
    g = t.groupby(keys)[cols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    return s


def plot(s, loss, kind, out):
    d = s[s.loss == loss]
    conds = CONDITIONS if kind == "p" else CONDITIONS[1:]
    fig, axes = plt.subplots(len(RULES), len(STATES), figsize=(4.4 * len(STATES), 2.9 * len(RULES)), sharex=True,
                             squeeze=False)
    for i, rule in enumerate(RULES):
        for j, st in enumerate(STATES):
            ax = axes[i, j]
            for md in MD_STYLE:
                for cond in conds:
                    g = d[(d.rule == rule) & (d.md == md) & (d.condition == cond)].sort_values("length_us")
                    if g.empty:
                        continue
                    ax.errorbar(g.length_us * (0.97 if md == "Tris-MD" else 1.03), g[f"{kind}_{st}_mean"],
                                yerr=g[f"{kind}_{st}_sd"], color=COND_COLOUR[cond], capsize=2, lw=1.2, ms=4,
                                **MD_STYLE[md], label=f"{cond}, {md}")
                if kind == "p":
                    g = d[(d.rule == rule) & (d.md == md) & (d.condition == "Tris_only")].sort_values("length_us")
                    ax.plot(g.length_us, g[f"prior_{st}_mean"], color="0.65", lw=2.5, alpha=0.5, ls=MD_STYLE[md]["ls"],
                            label=f"unweighted {md}")
            if kind == "ddF":
                ax.axhline(0, color="k", lw=0.6)
                ax.set_ylim(-1, 1)
            ax.set_xscale("log"); ax.set_xticks([0.25, 0.5, 1.08], ["0.25", "0.5", "1.08"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xlim(0.21, 1.3)
            if i == 0:
                ax.set_title(st, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{rule}\n" + ("population" if kind == "p" else "ΔΔF vs Tris_only buffer (kT)"))
            if i == len(RULES) - 1:
                ax.set_xlabel("aggregate MD time, 9 replicates (µs)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    title = ("coarse shape-state populations" if kind == "p" else
             "buffer-condition ΔΔF relative to the Tris_only buffer (−ln p_cond/p_Tris_only)")
    fig.suptitle(f"Tris-MD (solid) vs control-MD (dashed): {title}; fit loss {loss}; mean ± SD over 3 splits",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out / f"coarse_{'populations' if kind == 'p' else 'ddF_vs_buffer'}_{loss}.png", dpi=150)
    plt.close(fig)


def main():
    global FIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: CAMPAIGN_OUT[--bv-approach]")
    ap.add_argument("--bv-approach", choices=sorted(CAMPAIGN_SETS), default="scale",
                    help="scale: BV scale s on 20-80 (2026-11-14 runs); offset: fixed ln PF offset matched on 19-21 + 71-76 "
                         "(2026-12-07 runs); offset71: the same matched on 71-76 (2026-12-08 runs)")
    ap.add_argument("--fit-root", type=Path, default=FIT,
                    help="fitting dir that holds the runs (default: this checkout's fitting/)")
    args = ap.parse_args()
    FIT = args.fit_root
    args.out = args.out or HERE / CAMPAIGN_OUT[args.bv_approach]
    args.out.mkdir(parents=True, exist_ok=True)
    t = collect(*CAMPAIGN_SETS[args.bv_approach])
    t.to_csv(args.out / "coarse_states_per_split.csv", index=False)
    s = summarise(t)
    s.to_csv(args.out / "coarse_states_summary.csv", index=False)
    for loss in sorted(set(s.loss)):
        plot(s, loss, "p", args.out)
        plot(s, loss, "ddF", args.out)
    pd.set_option("display.width", 250)
    cols = ["md", "length_us", "condition"] + [f"ddF_{st}_mean" for st in STATES] + [f"ddF_{st}_sd" for st in STATES]
    for loss in sorted(set(s.loss)):
        for rule in RULES:
            d = s[(s.loss == loss) & (s.rule == rule) & (s.condition != "Tris_only")]
            print(f"\n== {loss} / {rule}")
            print(d[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
