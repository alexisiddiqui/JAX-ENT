#!/usr/bin/env python3
"""Recovery, fit and selection against fitting strength for a TeaA ISO recipe campaign (2026-12-02; restyled
2026-12-03 to the composite style of jaxent/examples/common/plotting/composite.py).

Reads <campaign>/_selection/{candidates.csv, picks.csv} written by analysis/select_iso_recipe.py. Replicates:
noise seed x split (9 per ensemble x sigma). S is the study scale of the fit objective chi2/cell + KL(w || u)/S.
Selection approaches: uniform prior (S = 0), GCI (rule D: ESS >= 10 %, fewest Sidak flags, then min F), min val chi2
(held-out sigma-weighted MSE), min val MSE (unweighted), best on path (max recovery among the candidates; a
reference, not a rule). Ensembles are hued (ISO-BI blue, ISO-TRI orange) throughout; selection approaches are hatched.

Pages (in <campaign>/_selection, or --out):
  recovery_vs_strength       columns ensemble x sigma; rows recovery vs S, ESS vs S, recovery of each pick (bars)
  selection_vs_strength      same columns; rows held-out chi2/cell vs S, held-out Sidak flags vs S, recovery bars
  strength_scatter_sigma<s>  columns ensemble; rows recovery, ESS, chi2/cell (filled held-out, open training) vs S,
                             every final state as a point
  selection_bars_sigma<s>    columns recovery, ESS, held-out chi2/cell; x = selection approach, one bar per ensemble
  figure_data/*.csv          the plotted numbers (write_figure_data), for figure-level regression tests

Second-round campaigns (manifest settings "prior", 2026-12-05): the S = 0 reference is the pooled prior p0, the fit
objective reads KL(w || p0), and the title says that held-out scores are not independent of the data (the pooled picks
were fitted on every split's training residues).
The page titles name the campaign's target layout (manifest settings "layout", 2026-12-03; residue if absent).

  python jaxent/examples/1_IsoValidation_OMass/analysis/plot_iso_recipe_recovery.py --runs <campaign dir>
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from jaxent.examples.common.plotting.composite import (  # noqa: E402
    COMPOSITE_RC, column_title, native_grid, panel_letter, row_label, wrap_title, wrapped_suptitle)

ENS = {"iso_bi": ("ISO-BI", "#1f77b4"), "iso_tri": ("ISO-TRI", "#ff7f0e")}
# (rule in picks.csv, display label, hatch, reference?)
RULES = (("prior", "uniform\nprior", "", True),
         ("ruleD_gci", "GCI", "////", False),
         ("val_sigma_mse_min", "min val\n$\\chi^2$", "xxx", False),
         ("val_mse_min", "min val\nMSE", "...", False),
         ("oracle", "best on\npath", "\\\\\\\\", True))
# picks drawn on the S paths: (rule, marker, filled, label)
PICK_MARKS = (("ruleD_gci", "^", True, "GCI pick"), ("val_sigma_mse_min", "o", False, r"min val $\chi^2$ pick"))
# metric: (row title, axis label, scale, y scale, y limits)
METRICS = {
    "rec": ("recovery", "recovery (%)", 1.0, "linear", (0, 105)),
    "ESS": ("effective sample size", "ESS (% of frames)", 100.0, "log", (1, 130)),
    "ho_chi2": (r"held-out $\chi^2$", r"$\chi^2$ / cell", 1.0, "log", None),
    "n_flags": ("Šidák flags", "flagged held-out cells", 1.0, "symlog", (-0.15, None)),
}
PASS_BI = 95.0
TITLE = (r"TeaA ISO control: fit $\chi^2 + \mathrm{KL}(w\,\Vert\,u)/S$, BV $\beta_c = 0.35$, $\beta_h = 2.0$ fixed, "
         "target 40 % open / 60 % closed")
PRIOR_LEGEND = "uniform prior"
LAYOUT_NAMES = {"residue": "residue-level uptake", "pepsin": "pepsin peptide uptake (106 peptides)"}
XLABEL = r"fitting strength $S$"
LETTERS = "ABCDEFG"


def ens_name(e):
    return ENS.get(e, (e, "0.3"))[0]


def ens_colour(e):
    return ENS.get(e, (e, "0.3"))[1]


def same_picks(picks, a, b):
    pa = picks[picks.rule == a].sort_values(["ensemble", "sigma", "seed", "split"])
    pb = picks[picks.rule == b].sort_values(["ensemble", "sigma", "seed", "split"])
    return len(pa) == len(pb) and np.allclose(pa.S.to_numpy(), pb.S.to_numpy()) and \
        (pa.kind.to_numpy() == pb.kind.to_numpy()).all()


def style_metric_axis(ax, m):
    _, _, _, ysc, ylim = METRICS[m]
    ax.set_xscale("log")
    if ysc == "symlog":
        ax.set_yscale("symlog", linthresh=1.0)
    else:
        ax.set_yscale(ysc)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(color="0.93", lw=0.5, zorder=0)


def reference_lines(ax, m, ens, prior_value):
    ax.axhline(prior_value, color=ens_colour(ens), ls="--", lw=1.1, zorder=2)
    if m == "rec" and ens == "iso_bi":
        ax.axhline(PASS_BI, color="0.35", ls=":", lw=1.1, zorder=1)
    if m == "ho_chi2":
        ax.axhline(1.0, color="0.35", ls="-.", lw=0.9, zorder=1)


def path_panel(ax, g, p, ens, m):
    """Every replicate's final-state path (faint), mean +- SD over replicates, prior, picks."""
    k = METRICS[m][2]
    col = ens_colour(ens)
    fin, prior = g[g.kind == "final"], g[g.kind == "prior"]
    for _, r in fin.groupby(["seed", "split"]):
        r = r.sort_values("S")
        ax.plot(r.S, k*r[m], color=col, lw=0.5, alpha=0.35, zorder=2)
    st = fin.groupby("S")[m].agg(["mean", "std"])
    lo = st["mean"]-st["std"]
    if METRICS[m][3] == "log":
        lo = lo.clip(lower=1e-3)
    ax.fill_between(st.index, k*lo, k*(st["mean"]+st["std"]), color=col, alpha=0.2, lw=0, zorder=2)
    ax.plot(st.index, k*st["mean"], color=col, lw=1.8, zorder=3)
    reference_lines(ax, m, ens, k*prior[m].mean())
    for rule, marker, filled, _ in PICK_MARKS:
        q = p[(p.rule == rule) & (p.kind == "final")]
        ax.scatter(q.S, k*q[m], marker=marker, s=52 if filled else 64, facecolor="0.1" if filled else "none",
                   edgecolor="0.1", linewidth=1.2, zorder=5)
    style_metric_axis(ax, m)


def bars_by_rule(ax, p, ens_list, m="rec", value_labels=True):
    """Bars per selection approach (hatched), one bar per ensemble (hued); mean +- SD, replicates as dots."""
    _, _, k, ysc, ylim = METRICS[m]
    rules = [r for r in RULES if r[0] in set(p.rule)]
    width = 0.8/len(ens_list)
    rng = np.random.default_rng(0)
    for e, ens in enumerate(ens_list):
        for r, (rule, _, hatch, ref) in enumerate(rules):
            v = k*p[(p.ensemble == ens) & (p.rule == rule)][m].to_numpy()
            if v.size == 0:
                continue
            x = r+(e-(len(ens_list)-1)/2)*width
            sd = v.std(ddof=1) if v.size > 1 else 0.0
            ax.bar(x, v.mean(), width*0.9, color=ens_colour(ens), alpha=0.45 if ref else 0.9, hatch=hatch,
                   edgecolor="0.15", lw=0.8, yerr=sd, error_kw=dict(lw=1, capsize=2.5), zorder=2)
            ax.scatter(x+rng.uniform(-width/4, width/4, v.size), v, s=9, color="0.1", zorder=3)
            if value_labels and m == "rec":
                ax.text(x, v.mean()+sd+1.5, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=10)
    if m == "rec" and "iso_bi" in ens_list:
        ax.axhline(PASS_BI, color="0.35", ls=":", lw=1.1, zorder=1)
    if m == "ho_chi2":
        ax.axhline(1.0, color="0.35", ls="-.", lw=0.9, zorder=1)
    ax.set_xticks(range(len(rules)), [r[1] for r in rules])
    if ysc == "symlog":
        ax.set_yscale("symlog", linthresh=1.0)
    else:
        ax.set_yscale(ysc)
    if m == "rec":
        ax.set_ylim(0, 110)
    elif ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color="0.93", lw=0.5, zorder=0)


def legend_handles(picks, with_chi2_one=False):
    eq = same_picks(picks, "val_sigma_mse_min", "val_mse_min")
    h = [Line2D([], [], color=ENS[e][1], lw=1.8, label=f"{ENS[e][0]}: mean ± SD over replicates")
         for e in sorted(set(picks.ensemble)) if e in ENS]
    h += [Line2D([], [], color="0.4", ls="--", lw=1.1, label=PRIOR_LEGEND),
          Line2D([], [], color="0.35", ls=":", lw=1.1, label="95 % pass mark (ISO-BI)")]
    if with_chi2_one:
        h += [Line2D([], [], color="0.35", ls="-.", lw=0.9, label=r"$\chi^2$ / cell = 1")]
    for rule, marker, filled, lab in PICK_MARKS:
        if rule == "val_sigma_mse_min" and eq:
            lab = r"min val $\chi^2$ pick (= min val MSE pick)"
        h += [Line2D([], [], marker=marker, ls="none", markersize=8, markerfacecolor="0.1" if filled else "none",
                     markeredgecolor="0.1", label=lab)]
    return h


def match_rows(axes, nrows):
    for i in range(nrows):
        lo = min(a.get_ylim()[0] for a in axes[i])
        hi = max(a.get_ylim()[1] for a in axes[i])
        for j, a in enumerate(axes[i]):
            a.set_ylim(lo, hi)
            if j:
                a.tick_params(labelleft=False)


def path_page(cand, picks, rows, run_name, path):
    cols = sorted({(r.ensemble, r.sigma) for r in cand.itertuples()})
    title = f"{TITLE} — {run_name} ({int((cand.kind == 'final').sum())} fits)"
    n_title = len(wrap_title(title, 130))
    fig, axes, labels = native_grid(len(rows)+1, len(cols), panel_in=(3.9, 2.8), height_ratios=[1.0]*len(rows)+[1.05],
                                    top_in=1.15 + 0.3 * n_title, hspace_in=0.75, bottom_in=0.75)   # 1.75 for two lines
    for j, (ens, sigma) in enumerate(cols):
        g = cand[(cand.ensemble == ens) & (cand.sigma == sigma)]
        p = picks[(picks.ensemble == ens) & (picks.sigma == sigma)]
        for i, m in enumerate(rows):
            path_panel(axes[i, j], g, p, ens, m)
            axes[i, j].set_xlabel(XLABEL)
            if j == 0:
                axes[i, j].set_ylabel(METRICS[m][1])
        bars_by_rule(axes[-1, j], p, [ens])
        if j == 0:
            axes[-1, j].set_ylabel("recovery of pick (%)")
        column_title(axes[0, j], f"{ens_name(ens)}, $\\sigma = {sigma:g}$")
        axes[0, j].title.set_color(ens_colour(ens))
    match_rows(axes, len(rows)+1)
    for i, m in enumerate(rows):
        row_label(labels[i], f"$\\mathbf{{{LETTERS[i]}}}$  {METRICS[m][0]}")
    row_label(labels[-1], f"$\\mathbf{{{LETTERS[len(rows)]}}}$  recovery by selection")
    fig.legend(handles=legend_handles(picks, with_chi2_one="ho_chi2" in rows), loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 1-(0.3 * n_title + 0.05)/fig.get_figheight()))
    wrapped_suptitle(fig, title, width=130)
    save(fig, path)


def scatter_page(cand, sigma, run_name, path):
    c = cand[cand.sigma == sigma]
    ens_list = sorted(c.ensemble.unique())
    rows = ("rec", "ESS", "ho_chi2")
    title = f"{TITLE}; noise $\\sigma = {sigma:g}$, every final state (9 replicates per $S$) — {run_name}"
    n_title = len(wrap_title(title, 95))
    fig, axes, labels = native_grid(len(rows), len(ens_list), panel_in=(5.0, 3.0), top_in=1.05 + 0.3 * n_title,
                                    hspace_in=0.25, bottom_in=0.7)   # 1.95 for a three-line title
    rng = np.random.default_rng(0)
    for j, ens in enumerate(ens_list):
        g = c[c.ensemble == ens]
        fin, prior = g[g.kind == "final"], g[g.kind == "prior"]
        col = ens_colour(ens)
        x = fin.S*np.exp(rng.uniform(-0.06, 0.06, len(fin)))          # small multiplicative jitter on log S
        for i, m in enumerate(rows):
            ax = axes[i, j]
            k = METRICS[m][2]
            ax.scatter(x, k*fin[m], s=10, color=col, alpha=0.45, lw=0, zorder=3)
            mean = fin.groupby("S")[m].mean()
            ax.plot(mean.index, k*mean.values, color=col, lw=1.6, zorder=4)
            reference_lines(ax, m, ens, k*prior[m].mean())
            if m == "ho_chi2":
                ax.scatter(x, fin.train_chi2, s=12, facecolor="none", edgecolor=col, alpha=0.6, lw=0.7, zorder=3)
                mt = fin.groupby("S").train_chi2.mean()
                ax.plot(mt.index, mt.values, color=col, lw=1.2, ls=":", zorder=4)
            style_metric_axis(ax, m)
            if j == 0:
                ax.set_ylabel(METRICS[m][1])
            if i < len(rows)-1:
                ax.tick_params(labelbottom=False)
        axes[-1, j].set_xlabel(XLABEL)
        column_title(axes[0, j], ens_name(ens))
        axes[0, j].title.set_color(col)
    match_rows(axes, len(rows))
    for i, row_title in enumerate(("recovery", "effective sample size", r"$\chi^2$")):
        row_label(labels[i], f"$\\mathbf{{{LETTERS[i]}}}$  {row_title}")
    h = [Line2D([], [], marker="o", color=ens_colour(e), lw=1.6, markersize=5, label=f"{ens_name(e)}: final states, mean")
         for e in ens_list]
    h += [Line2D([], [], color="0.4", ls="--", lw=1.1, label=PRIOR_LEGEND),
          Line2D([], [], color="0.35", ls=":", lw=1.1, label="95 % pass mark (ISO-BI)"),
          Line2D([], [], color="0.35", ls="-.", lw=0.9, label=r"$\chi^2$ / cell = 1"),
          Line2D([], [], marker="o", ls="-", color="0.4", markersize=5, label=r"$\chi^2$ held-out (filled)"),
          Line2D([], [], marker="o", ls=":", color="0.4", markerfacecolor="none", markersize=5,
                 label=r"$\chi^2$ training (open)")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1-(0.3 * n_title + 0.05)/fig.get_figheight()))
    wrapped_suptitle(fig, title, width=95)
    save(fig, path)


def bars_page(picks, sigma, run_name, path):
    p = picks[picks.sigma == sigma]
    ens_list = sorted(p.ensemble.unique())
    mets = ("rec", "ESS", "ho_chi2")
    title = (f"{TITLE}; noise $\\sigma = {sigma:g}$: the pick of each selection approach "
             f"(mean ± SD, 9 replicates as dots; pale = references) — {run_name}")
    n_title = len(wrap_title(title, 150))
    fig, axes, _ = native_grid(1, len(mets), panel_in=(4.6, 3.4), label_in=0.0, left_in=0.85, wspace_in=0.95,
                               top_in=0.85 + 0.3 * n_title, bottom_in=0.75)   # 1.45 for a two-line title
    for i, m in enumerate(mets):
        ax = axes[0, i]
        bars_by_rule(ax, p, ens_list, m)
        ax.set_ylabel(METRICS[m][1] if m != "ho_chi2" else r"held-out $\chi^2$ / cell")
        column_title(ax, METRICS[m][0])
        panel_letter(ax, LETTERS[i])
    h = [Patch(facecolor=ens_colour(e), edgecolor="0.15", label=ens_name(e)) for e in ens_list]
    h += [Patch(facecolor="white", edgecolor="0.15", hatch=r[2], label=r[1].replace("\n", " "))
          for r in RULES if r[0] in set(p.rule)]
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, handlelength=2.2, handleheight=1.3,
               bbox_to_anchor=(0.5, 1-(0.3 * n_title - 0.05)/fig.get_figheight()))   # 0.55 for two lines
    wrapped_suptitle(fig, title, width=150)
    save(fig, path)


FIG_METRICS = ("rec", "ESS", "ho_chi2", "n_flags", "train_chi2")


def write_figure_data(cand, picks, out):
    """The numbers the pages plot, in their native units (ESS as a fraction), to <out>/figure_data/*.csv.

    paths      mean and SD over replicates of each final-state metric per (ensemble, sigma, S): the path-page lines and
               bands and the scatter-page means
    priors     the S = 0 reference (mean over replicates) per (ensemble, sigma): the dashed lines
    points     every final state: the faint paths and the scatter dots
    picks      every pick of every selection approach: the markers on the paths and the dots on the bars
    pick_bars  mean and SD (ddof 1) over replicates of each approach's picks: the bars and error bars
    Compared with the golden copy by common/compare_figure_data.py (spec: ../figure_data.yaml).
    """
    d = out/"figure_data"
    d.mkdir(parents=True, exist_ok=True)
    fin, prior = cand[cand.kind == "final"], cand[cand.kind == "prior"]
    cell = ["ensemble", "sigma"]
    st = fin.groupby(cell+["S"])[list(FIG_METRICS)].agg(["mean", "std"])
    st.columns = [f"{m}_{a}" for m, a in st.columns]
    st.reset_index().to_csv(d/"paths.csv", index=False)
    pr = prior.groupby(cell)[list(FIG_METRICS)].mean().add_suffix("_mean")
    pr.reset_index().to_csv(d/"priors.csv", index=False)
    fin.sort_values(cell+["seed", "split", "S"])[cell+["seed", "split", "S", *FIG_METRICS]].to_csv(
        d/"points.csv", index=False)
    keep = ["rule", *cell, "seed", "split", "S", "kind", "rec", "ESS", "ho_chi2", "n_flags"]
    picks.sort_values(["rule", *cell, "seed", "split"])[keep].to_csv(d/"picks.csv", index=False)
    rows = []
    for (rule, ens, sigma), g in picks.groupby(["rule", *cell]):
        row = dict(rule=rule, ensemble=ens, sigma=sigma, n=len(g))
        for m in ("rec", "ESS", "ho_chi2"):
            v = g[m].to_numpy(float)
            row[f"{m}_mean"], row[f"{m}_sd"] = v.mean(), (v.std(ddof=1) if v.size > 1 else 0.0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(d/"pick_bars.csv", index=False)
    print(f"Saved {d}/{{paths,priors,points,picks,pick_bars}}.csv")


def save(fig, path):
    for ext in ("png", "pdf"):            # stem may contain dots (sigma0.01): append, never with_suffix
        fig.savefig(f"{path}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="campaign dir (with _selection/ from select_iso_recipe.py)")
    ap.add_argument("--out", type=Path, help="output dir (default: <campaign>/_selection)")
    args = ap.parse_args()
    runs = args.runs.resolve()
    sel = runs/"_selection"
    out = (args.out or sel).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(sel/"candidates.csv")
    picks = pd.read_csv(sel/"picks.csv")
    mpath = runs/"manifest.json"
    layout = json.loads(mpath.read_text()).get("settings", {}).get("layout", "residue") if mpath.exists() else "residue"
    global TITLE, RULES, PRIOR_LEGEND
    TITLE = TITLE.replace("TeaA ISO control:", f"TeaA ISO control, {LAYOUT_NAMES.get(layout, layout)}:")
    prior = json.loads(mpath.read_text()).get("settings", {}).get("prior") if mpath.exists() else None
    if prior is not None:
        rule = {"ruleD_gci": "GCI"}.get(prior["rule"], prior["rule"])
        PRIOR_LEGEND = f"pooled {rule} prior $p_0$"
        RULES = tuple((r[0], f"pooled {rule}\nprior $p_0$", *r[2:]) if r[0] == "prior" else r for r in RULES)
        TITLE = (TITLE.replace("TeaA ISO control,", "TeaA ISO control round 2,")
                 .replace(r"\mathrm{KL}(w\,\Vert\,u)", r"\mathrm{KL}(w\,\Vert\,p_0)")
                 + f"; $p_0$ = pooled round-1 {rule} picks (held-out scores not independent)")
    write_figure_data(cand, picks, out)
    with plt.rc_context(COMPOSITE_RC):
        path_page(cand, picks, ("rec", "ESS"), runs.name, out/"recovery_vs_strength")
        path_page(cand, picks, ("ho_chi2", "n_flags"), runs.name, out/"selection_vs_strength")
        for sigma in sorted(cand.sigma.unique()):
            scatter_page(cand, sigma, runs.name, out/f"strength_scatter_sigma{sigma:g}")
            bars_page(picks, sigma, runs.name, out/f"selection_bars_sigma{sigma:g}")


if __name__ == "__main__":
    main()
