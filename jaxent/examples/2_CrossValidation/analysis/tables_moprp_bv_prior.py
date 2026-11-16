#!/usr/bin/env python3
"""Markdown result tables for docs/moprp_bv_prior_20261116/ (MoPrP folds, averaging/online BV, BV prior calibration).

Reads the (untracked) campaign outputs and writes docs/moprp_bv_prior_20261116/tables.md:
  T1  block vs sequence-cluster-stratified folds (recipe arm)        analysis/_moprp_recipe_avgbv_20261114,
                                                                     analysis/_moprp_recipe_seqclu3_20261114
  T2  rate vs frame_uptake, online BV on top of delta                analysis/_moprp_recipe_avgbv_20261114
  T3  median-calibrated BV priors (inspection, no fits)              fitting/jaxENT/_moprp_bv_calibration_20261115
  T4  stage 1: single-structure offset vs scale x averaging mode     analysis/_moprp_bv_prior_20261116
Selections: rule D (and C where shown) on the 'final' pool (prior + final states), 6 block folds unless stated.

  python jaxent/examples/2_CrossValidation/analysis/tables_moprp_bv_prior.py [--out docs/moprp_bv_prior_20261116/tables.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = EXPERIMENT.parents[2]
RECIPE = "kl_dg_p0_adam0.1"
AVGBV = HERE/"_moprp_recipe_avgbv_20261114"
SEQCLU = HERE/"_moprp_recipe_seqclu3_20261114"
CALIB = EXPERIMENT/"fitting"/"jaxENT"/"_moprp_bv_calibration_20261115"
STAGE1 = HERE/"_moprp_bv_prior_20261116"


def md(df, floatfmt=".2f"):
    cols = list(df.columns)
    fmt = lambda v: (f"{v:{floatfmt}}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def picks(campaign, rules=("D",), pool="final"):
    s = pd.read_csv(campaign/"selection.csv")
    s = s[(s["pool"] == pool) & s.rule.isin(rules)]
    for col, fixed in (("bv_bc", 0.35), ("bv_bh", 2.0)):   # fixed-BV rows carry no BV columns: production 0.35 / 2.0
        s = s.assign(**{col: s[col].fillna(fixed) if col in s else fixed})
    return (s.groupby(["ensemble", "arm", "rule"])
            .agg(rec=("rec", "mean"), rec_sd=("rec", "std"), rec_min=("rec", "min"), ho_chi2=("ho_chi2", "mean"),
                 flags=("ho_n_flags", "mean"), ESS=("ESS", "mean"), S_median=("S", "median"),
                 n_prior_picks=("kind", lambda k: int((k == "prior").sum())), bc=("bv_bc", "median"),
                 bh=("bv_bh", "median"), n=("rec", "size"))
            .reset_index())


def prior_rows(campaign):
    c = pd.read_csv(campaign/"candidates.csv")
    c = c[c.kind == "prior"]
    return (c.groupby(["ensemble", "arm"]).agg(p0_ho_chi2=("ho_chi2", "mean"), p0_flags=("ho_n_flags", "mean"),
                                               p0_rec=("rec", "mean")).reset_index())


def rec_txt(df):
    return df.assign(recovery=[f"{m:.1f} ± {s:.1f} ({lo:.1f})" for m, s, lo in zip(df.rec, df.rec_sd, df.rec_min)])


def t1():
    blocks = picks(AVGBV)
    blocks = blocks[blocks.arm == RECIPE].assign(folds="6 contiguous blocks")
    strat = picks(SEQCLU)
    strat = strat[strat.arm == RECIPE].assign(folds="3 sequence-cluster stratified (peptide-disjoint)")
    df = rec_txt(pd.concat([blocks, strat]))
    return md(df[["ensemble", "folds", "recovery", "ho_chi2", "flags", "ESS", "S_median"]])


def t2():
    df = picks(AVGBV)
    df = df.merge(prior_rows(AVGBV), on=["ensemble", "arm"])
    df["arm"] = df.arm.str.replace(RECIPE, "recipe", regex=False)
    df = rec_txt(df)
    return md(df[["ensemble", "arm", "recovery", "ho_chi2", "flags", "ESS", "S_median", "n_prior_picks", "bc", "bh",
                  "p0_ho_chi2"]])


def t3():
    c = pd.read_csv(CALIB/"calibration.csv")
    order = {"single": 0, "uniform": 1, "pooled_all": 2, "pooled_rate": 3, "pooled_frame_uptake": 4, "-": 5, "p0": 6}
    c = c[c.calibrated_at != "p0"].copy()
    c["source"] = [("production delta" if a == "production" else "uncalibrated" if a == "none" else s)
                   for a, s in zip(c.approach, c.calibrated_at)]
    c["form"] = c.approach.where(~c.approach.isin(["production", "none"]), "-")
    c["o"] = c.calibrated_at.map(order)
    c = c.sort_values(["ensemble", "mode", "o", "form"])
    return md(c[["ensemble", "mode", "source", "form", "s", "delta", "bv_bc", "bv_bh", "median_eff_uniform",
                 "median_eff_p0", "chi2_uniform", "chi2_p0"]].rename(
        columns={"median_eff_uniform": "median lnPF_eff (uniform)", "median_eff_p0": "median lnPF_eff (p0)",
                 "chi2_uniform": "chi2/cell (uniform)", "chi2_p0": "chi2/cell (p0)"}), ".3f")


def t4():
    df = picks(STAGE1, rules=("D", "C")).merge(prior_rows(STAGE1), on=["ensemble", "arm"])
    df["arm"] = df.arm.str.replace(f"{RECIPE}_cal-single-", "", regex=False)
    df = rec_txt(df).sort_values(["ensemble", "arm", "rule"])
    return md(df[["ensemble", "arm", "rule", "recovery", "ho_chi2", "flags", "ESS", "S_median", "n_prior_picks",
                  "p0_ho_chi2", "p0_flags"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO/"docs"/"moprp_bv_prior_20261116"/"tables.md")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    head = ("# MoPrP tables (generated)\n\nGenerated by `jaxent/examples/2_CrossValidation/analysis/"
            "tables_moprp_bv_prior.py` from the untracked campaign outputs; do not edit by hand.  Recovery = mean ± "
            "SD (min) over folds; ho_chi2 = held-out chi2/cell; flags = held-out Sidak flags; ESS fraction; "
            "S_median = median selected S (0 = p0); n_prior_picks = folds whose pick is p0 itself; bc/bh = median "
            "BV parameters of the picks; p0_* = the prior (S = 0) scored the same way.\n")
    parts = [head,
             "## T1. Fold design (recipe arm, rule D, final pool)\n\n" + t1(),
             "## T2. Averaging mode and online BV on top of the production delta (rule D, final pool)\n\n"
             "`frameuptake` = frame_uptake averaging, BV fixed; `bvfree` = bc/bh trainable, no penalty; "
             "`bvL1_l` / `bvL2_l` = bc/bh trainable with an L1 / L2 penalty to 0.35 / 2.0, slot weight l.\n\n" + t2(),
             "## T3. Median-calibrated BV priors (inspection, no fits)\n\n"
             "Target median ln PF 4.12 over the 49 residues with median.pfact > 0.  source: single = topology "
             "structure MoPrP_max_plddt_4334.pdb (one frame); uniform = the ensemble at uniform weights with the "
             "mode's effective ln PF; pooled_* = median of the uniform calibrations over both ensembles (and both "
             "modes for pooled_all).  The calibrated forward is evaluated at uniform and p0 weights over all 14 "
             "peptides x 15 timepoints (pooled sigma).\n\n" + t3(),
             "## T4. Stage 1: single-structure prior, offset vs scale (RW only)\n\n"
             "Single-structure prior: offset delta -3.2653 (k_int * exp(-delta), bc/bh 0.35/2.0) or scale "
             "s 0.5578 (bc/bh 0.195/1.116).  Rules D and C on the final pool.\n\n" + t4()]
    args.out.write_text("\n\n".join(parts) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
